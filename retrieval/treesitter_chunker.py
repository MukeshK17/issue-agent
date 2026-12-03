"""Multi-language syntax chunking via Tree-sitter with graceful fallback.

Extends AST-aware chunking beyond Python to JavaScript, TypeScript, TSX, and Markdown
without making network calls. Falls back gracefully to Python AST, Markdown heading
segmentation, or fixed sliding windows when Tree-sitter grammars are unavailable.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from typing import Protocol

from retrieval.chunking import CodeChunk, chunk_ast_python, chunk_fixed_window

EXTENSION_TO_LANGUAGE: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".md": "markdown",
    ".markdown": "markdown",
}

TARGET_NODE_TYPES: dict[str, set[str]] = {
    "javascript": {
        "function_declaration",
        "class_declaration",
        "export_statement",
        "lexical_declaration",
    },
    "typescript": {
        "function_declaration",
        "class_declaration",
        "interface_declaration",
        "type_alias_declaration",
        "export_statement",
        "lexical_declaration",
    },
    "tsx": {
        "function_declaration",
        "class_declaration",
        "interface_declaration",
        "type_alias_declaration",
        "export_statement",
        "lexical_declaration",
    },
    "markdown": {
        "section",
        "atx_heading",
    },
    "python": {
        "function_definition",
        "class_definition",
        "decorated_definition",
    },
}

FUNCTION_NODE_TYPES = {
    "function_declaration",
    "function_definition",
    "function_expression",
    "arrow_function",
    "generator_function",
    "generator_function_declaration",
    "method_definition",
}

CLASS_NODE_TYPES = {
    "class",
    "class_declaration",
    "class_definition",
    "interface_declaration",
}

WRAPPER_NODE_TYPES = {
    "export_statement",
    "lexical_declaration",
    "decorated_definition",
}

ATX_HEADING_REGEX = re.compile(r"^\s{0,3}#{1,6}(?:\s|$)")
FENCE_OPEN_REGEX = re.compile(r"^\s{0,3}(`{3,}|~{3,})")
FENCE_CLOSE_REGEX = re.compile(r"^\s{0,3}(`{3,}|~{3,})\s*$")


class SyntaxNodeProtocol(Protocol):
    """Minimal structural protocol matching Tree-sitter Node objects."""

    @property
    def type(self) -> str: ...

    @property
    def start_point(self) -> tuple[int, int]: ...

    @property
    def end_point(self) -> tuple[int, int]: ...

    @property
    def children(self) -> Sequence[SyntaxNodeProtocol]: ...


class SyntaxTreeProtocol(Protocol):
    """Minimal structural protocol matching Tree-sitter Tree objects."""

    @property
    def root_node(self) -> SyntaxNodeProtocol: ...


class SyntaxParserProtocol(Protocol):
    """Minimal structural protocol matching Tree-sitter Parser instances."""

    def parse(self, source: bytes) -> SyntaxTreeProtocol:
        ...


def detect_language(path: str) -> str | None:
    """Infer programming or markup language from file extension."""
    lower = path.lower()
    for ext, lang in EXTENSION_TO_LANGUAGE.items():
        if lower.endswith(ext):
            return lang
    return None


def _default_parser_factory(language: str) -> SyntaxParserProtocol | None:
    """Attempt to construct an offline Tree-sitter parser for the given language."""
    try:
        from tree_sitter import Language, Parser  # type: ignore[import-not-found]
    except ImportError:
        return None

    grammar_modules = {
        "python": "tree_sitter_python",
        "javascript": "tree_sitter_javascript",
        "typescript": "tree_sitter_typescript",
        "tsx": "tree_sitter_typescript",
        "markdown": "tree_sitter_markdown",
    }
    mod_name = grammar_modules.get(language)
    if mod_name is None:
        return None

    try:
        mod = __import__(mod_name)
        if language == "tsx":
            lang_fn = getattr(mod, "language_tsx", None)
        elif language == "typescript":
            lang_fn = getattr(mod, "language_typescript", None)
        else:
            lang_fn = getattr(mod, "language", None)
        if lang_fn is None:
            return None
        ts_lang = Language(lang_fn())
        return Parser(ts_lang)  # type: ignore[no-any-return]
    except (ImportError, AttributeError, TypeError, RuntimeError):
        return None


def _classify_wrapper_children(node: SyntaxNodeProtocol) -> str:
    for child in node.children:
        if child.type in CLASS_NODE_TYPES:
            return "class"
        if child.type in FUNCTION_NODE_TYPES:
            return "function"
        # Recurse through intermediate declarator/value wrappers (e.g. variable_declarator)
        nested = _classify_wrapper_children(child)
        if nested != "module_block":
            return nested
    return "module_block"


def _classify_node_kind(node: SyntaxNodeProtocol) -> str:
    node_type = node.type
    if node_type in CLASS_NODE_TYPES:
        return "class"
    if node_type in FUNCTION_NODE_TYPES:
        return "function"
    if node_type in WRAPPER_NODE_TYPES:
        return _classify_wrapper_children(node)
    return "module_block"


def _collect_uncovered_blocks(
    path: str,
    lines: list[str],
    covered_lines: set[int],
) -> list[CodeChunk]:
    blocks: list[CodeChunk] = []
    uncovered_start: int | None = None

    for lineno in range(1, len(lines) + 1):
        if lineno not in covered_lines:
            if uncovered_start is None:
                uncovered_start = lineno
        else:
            if uncovered_start is not None:
                chunk_lines = lines[uncovered_start - 1 : lineno - 1]
                if "".join(chunk_lines).strip():
                    blocks.append(
                        CodeChunk(
                            chunk_id=f"{path}#L{uncovered_start}-L{lineno - 1}",
                            path=path,
                            start_line=uncovered_start,
                            end_line=lineno - 1,
                            content="".join(chunk_lines),
                            kind="module_block",
                        )
                    )
                uncovered_start = None

    if uncovered_start is not None:
        chunk_lines = lines[uncovered_start - 1 :]
        if "".join(chunk_lines).strip():
            blocks.append(
                CodeChunk(
                    chunk_id=f"{path}#L{uncovered_start}-L{len(lines)}",
                    path=path,
                    start_line=uncovered_start,
                    end_line=len(lines),
                    content="".join(chunk_lines),
                    kind="module_block",
                )
            )

    return blocks


def _collect_markdown_sections(
    path: str,
    lines: list[str],
    root_node: SyntaxNodeProtocol,
) -> tuple[list[CodeChunk], set[int]]:
    """Extract non-overlapping Markdown section chunks from nested Tree-sitter section nodes."""
    chunks: list[CodeChunk] = []
    covered_lines: set[int] = set()

    def _visit(node: SyntaxNodeProtocol) -> None:
        if node.type != "section":
            for child in node.children:
                _visit(child)
            return

        child_sections = [c for c in node.children if c.type == "section"]
        start_line = node.start_point[0] + 1
        if child_sections:
            end_line = min(len(lines), child_sections[0].start_point[0])
        elif node.end_point[1] == 0 and node.end_point[0] > node.start_point[0]:
            end_line = min(len(lines), node.end_point[0])
        else:
            end_line = min(len(lines), node.end_point[0] + 1)

        if end_line >= start_line:
            chunk_text = "".join(lines[start_line - 1 : end_line])
            if chunk_text.strip():
                chunks.append(
                    CodeChunk(
                        chunk_id=f"{path}::section#L{start_line}-L{end_line}",
                        path=path,
                        start_line=start_line,
                        end_line=end_line,
                        content=chunk_text,
                        kind="module_block",
                    )
                )
                covered_lines.update(range(start_line, end_line + 1))

        for child_sec in child_sections:
            _visit(child_sec)

    _visit(root_node)
    return chunks, covered_lines


def _extract_chunks_from_tree(
    path: str,
    content: str,
    language: str,
    tree: SyntaxTreeProtocol,
) -> list[CodeChunk]:
    lines = content.splitlines(keepends=True)
    if not lines:
        return []

    if language == "markdown":
        md_chunks, md_covered = _collect_markdown_sections(path, lines, tree.root_node)
        if md_chunks:
            md_chunks.extend(_collect_uncovered_blocks(path, lines, md_covered))
            md_chunks.sort(key=lambda c: (c.start_line, c.end_line))
            return md_chunks

    target_types = TARGET_NODE_TYPES.get(language, set())
    chunks: list[CodeChunk] = []
    covered_lines: set[int] = set()

    for node in tree.root_node.children:
        if node.type not in target_types:
            continue
        start_line = node.start_point[0] + 1
        end_line = min(len(lines), node.end_point[0] + 1)
        if end_line < start_line:
            continue
        chunk_text = "".join(lines[start_line - 1 : end_line])
        if not chunk_text.strip():
            continue
        chunks.append(
            CodeChunk(
                chunk_id=f"{path}::{node.type}#L{start_line}-L{end_line}",
                path=path,
                start_line=start_line,
                end_line=end_line,
                content=chunk_text,
                kind=_classify_node_kind(node),
            )
        )
        covered_lines.update(range(start_line, end_line + 1))

    chunks.extend(_collect_uncovered_blocks(path, lines, covered_lines))
    chunks.sort(key=lambda c: (c.start_line, c.end_line))

    return chunks


def _chunk_markdown_headings(path: str, content: str) -> list[CodeChunk]:
    """Chunk Markdown files along valid ATX heading boundaries outside fenced code blocks."""
    lines = content.splitlines(keepends=True)
    if not lines:
        return []

    heading_indices: list[int] = []
    active_fence_char: str | None = None
    active_fence_len = 0

    for idx, line in enumerate(lines):
        fence_match = FENCE_OPEN_REGEX.match(line)
        if active_fence_char is None:
            if fence_match:
                fence = fence_match.group(1)
                active_fence_char = fence[0]
                active_fence_len = len(fence)
                continue
            if ATX_HEADING_REGEX.match(line):
                heading_indices.append(idx)
        else:
            close_match = FENCE_CLOSE_REGEX.match(line)
            if close_match:
                fence = close_match.group(1)
                if fence[0] == active_fence_char and len(fence) >= active_fence_len:
                    active_fence_char = None
                    active_fence_len = 0

    if not heading_indices:
        return chunk_fixed_window(path, content)

    chunks: list[CodeChunk] = []
    if heading_indices[0] > 0:
        preamble = "".join(lines[: heading_indices[0]])
        if preamble.strip():
            chunks.append(
                CodeChunk(
                    chunk_id=f"{path}#L1-L{heading_indices[0]}",
                    path=path,
                    start_line=1,
                    end_line=heading_indices[0],
                    content=preamble,
                    kind="module_block",
                )
            )

    for i, start_idx in enumerate(heading_indices):
        end_idx = heading_indices[i + 1] if i + 1 < len(heading_indices) else len(lines)
        section_text = "".join(lines[start_idx:end_idx])
        if section_text.strip():
            chunks.append(
                CodeChunk(
                    chunk_id=f"{path}::section#L{start_idx + 1}-L{end_idx}",
                    path=path,
                    start_line=start_idx + 1,
                    end_line=end_idx,
                    content=section_text,
                    kind="module_block",
                )
            )

    return chunks if chunks else chunk_fixed_window(path, content)


def chunk_with_treesitter(
    path: str,
    content: str,
    window_lines: int = 50,
    overlap_lines: int = 15,
    parser_factory: Callable[[str], SyntaxParserProtocol | None] | None = None,
) -> list[CodeChunk]:
    """Chunk source or Markdown files via Tree-sitter syntax trees with fallback.

    Supports `.py`, `.js`/`.jsx`/`.mjs`, `.ts`, `.tsx`, and `.md`/`.markdown`.
    Falls back to Python `ast` for `.py`, heading sectioning for `.md`, and
    fixed sliding window when Tree-sitter parsers are unavailable.
    """
    if not content.strip():
        return []

    language = detect_language(path)
    if language is None:
        return chunk_fixed_window(
            path,
            content,
            window_lines=window_lines,
            overlap_lines=overlap_lines,
        )

    factory = parser_factory or _default_parser_factory
    parser = factory(language)

    if parser is not None:
        try:
            tree = parser.parse(content.encode("utf-8"))
            ts_chunks = _extract_chunks_from_tree(path, content, language, tree)
            if ts_chunks:
                return ts_chunks
        except (ValueError, RuntimeError, TypeError):
            pass

    if language == "python":
        return chunk_ast_python(path, content)
    if language == "markdown":
        return _chunk_markdown_headings(path, content)

    return chunk_fixed_window(
        path,
        content,
        window_lines=window_lines,
        overlap_lines=overlap_lines,
    )
