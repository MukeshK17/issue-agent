"""Code chunking strategies for retrieval.

Provides fixed-size sliding window chunking and AST-based syntactic chunking
for Python source code.
"""

import ast
import warnings
from dataclasses import dataclass

# Future feature hook: Support tree-sitter for multi-language AST chunking (JS/TS/Rust)


@dataclass
class CodeChunk:
    chunk_id: str
    path: str
    start_line: int
    end_line: int
    content: str
    kind: str  # "fixed", "function", "class", "module_block"


def chunk_fixed_window(
    path: str,
    content: str,
    window_lines: int = 50,
    overlap_lines: int = 15,
) -> list[CodeChunk]:
    """Partition code into sliding line windows with configured overlap."""
    lines = content.splitlines(keepends=True)
    if not lines:
        return []

    chunks: list[CodeChunk] = []
    step = max(1, window_lines - overlap_lines)
    for i in range(0, len(lines), step):
        chunk_lines = lines[i : i + window_lines]
        start_line = i + 1
        end_line = i + len(chunk_lines)
        chunk_text = "".join(chunk_lines)
        chunk_id = f"{path}#L{start_line}-L{end_line}"
        chunks.append(
            CodeChunk(
                chunk_id=chunk_id,
                path=path,
                start_line=start_line,
                end_line=end_line,
                content=chunk_text,
                kind="fixed",
            )
        )
        if end_line >= len(lines):
            break
    return chunks


def chunk_ast_python(path: str, content: str) -> list[CodeChunk]:
    """Partition Python code along syntactic boundaries (functions and classes)."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(content)
    except (SyntaxError, ValueError, RecursionError):
        # Fallback to fixed-window if Python AST parsing fails
        return chunk_fixed_window(path, content)

    lines = content.splitlines(keepends=True)
    if not lines:
        return []

    chunks: list[CodeChunk] = []
    covered_lines: set[int] = set()

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            start_line = node.lineno
            end_line = getattr(node, "end_lineno", node.lineno)
            chunk_lines = lines[start_line - 1 : end_line]
            chunk_text = "".join(chunk_lines)
            kind = "class" if isinstance(node, ast.ClassDef) else "function"
            chunk_id = f"{path}::{node.name}#L{start_line}-L{end_line}"
            chunks.append(
                CodeChunk(
                    chunk_id=chunk_id,
                    path=path,
                    start_line=start_line,
                    end_line=end_line,
                    content=chunk_text,
                    kind=kind,
                )
            )
            covered_lines.update(range(start_line, end_line + 1))

    # Catch remaining top-level module code (imports, global constants)
    uncovered_start = None
    for lineno in range(1, len(lines) + 1):
        if lineno not in covered_lines:
            if uncovered_start is None:
                uncovered_start = lineno
        else:
            if uncovered_start is not None:
                chunk_lines = lines[uncovered_start - 1 : lineno - 1]
                text = "".join(chunk_lines).strip()
                if text:
                    chunks.append(
                        CodeChunk(
                            chunk_id=f"{path}#L{uncovered_start}-L{lineno-1}",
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
        text = "".join(chunk_lines).strip()
        if text:
            chunks.append(
                CodeChunk(
                    chunk_id=f"{path}#L{uncovered_start}-L{len(lines)}",
                    path=path,
                    start_line=uncovered_start,
                    end_line=len(lines),
                    content="".join(chunk_lines),
                    kind="module_block",
                )
            )

    return chunks if chunks else chunk_fixed_window(path, content)


def chunk_file(path: str, content: str, strategy: str = "ast") -> list[CodeChunk]:
    """Dispatch chunking strategy for a file."""
    if strategy == "treesitter":
        from retrieval.treesitter_chunker import chunk_with_treesitter

        return chunk_with_treesitter(path, content)
    if strategy == "ast":
        if path.endswith(".py"):
            return chunk_ast_python(path, content)
        from retrieval.treesitter_chunker import chunk_with_treesitter, detect_language

        if detect_language(path) is not None:
            return chunk_with_treesitter(path, content)
    return chunk_fixed_window(path, content)
