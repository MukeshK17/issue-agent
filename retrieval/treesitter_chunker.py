"""Multi-language syntax chunking via Tree-sitter with graceful fallback.

Extends AST-aware chunking beyond Python to JavaScript, TypeScript, and Markdown
without making network calls. Falls back gracefully to fixed sliding windows when
optional Tree-sitter grammars are unavailable in the runtime environment.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Protocol

from retrieval.chunking import CodeChunk, chunk_ast_python, chunk_fixed_window

EXTENSION_TO_LANGUAGE: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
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
        "markdown": "tree_sitter_markdown",
    }
    mod_name = grammar_modules.get(language)
    if mod_name is None:
        return None

    try:
        mod = __import__(mod_name)
        lang_fn = getattr(mod, "language_typescript", None) if language == "typescript" else getattr(mod, "language", None)
        if lang_fn is None:
            return None
        ts_lang = Language(lang_fn())
        return Parser(ts_lang)  # type: ignore[no-any-return]
    except (ImportError, AttributeError, TypeError, RuntimeError):
        return None


def _classify_node_kind(node_type: str) -> str:
    if "class" in node_type or "interface" in node_type:
        return "class"
    if "function" in node_type or "method" in node_type or "lexical" in node_type:
        return "function"
    return "module_block"


def _extract_chunks_from_tree(
    path: str,
    content: str,
    language: str,
    tree: SyntaxTreeProtocol,
) -> list[CodeChunk]:
    lines = content.splitlines(keepends=True)
    if not lines:
        return []

    target_types = TARGET_NODE_TYPES.get(language, set())
    chunks: list[CodeChunk] = []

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
                kind=_classify_node_kind(node.type),
            )
        )

    return chunks


def _chunk_markdown_headings(path: str, content: str) -> list[CodeChunk]:
    """Chunk Markdown files cleanly along top-level/secondary heading boundaries."""
    lines = content.splitlines(keepends=True)
    if not lines:
        return []

    heading_indices = [
        idx for idx, line in enumerate(lines) if line.lstrip().startswith("#")
    ]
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

    Supports `.py`, `.js`/`.jsx`, `.ts`/`.tsx`, and `.md`/`.markdown`.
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
