"""Unit tests for retrieval/chunking.py."""

from retrieval.chunking import chunk_ast_python, chunk_file, chunk_fixed_window


def test_chunk_fixed_window() -> None:
    lines = "\n".join(f"line_{i}" for i in range(100))
    chunks = chunk_fixed_window("test.py", lines, window_lines=30, overlap_lines=10)
    assert len(chunks) > 1
    assert chunks[0].start_line == 1
    assert chunks[0].end_line == 30
    assert chunks[1].start_line == 21
    assert chunks[0].kind == "fixed"


def test_chunk_ast_python() -> None:
    code = '''import os

GLOBAL_VAR = 42

def add_numbers(a: int, b: int) -> int:
    return a + b

class Calculator:
    def multiply(self, x: int, y: int) -> int:
        return x * y
'''
    chunks = chunk_ast_python("calc.py", code)
    kinds = [c.kind for c in chunks]
    assert "function" in kinds
    assert "class" in kinds
    func_chunk = next(c for c in chunks if c.kind == "function")
    assert "add_numbers" in func_chunk.chunk_id
    assert "def add_numbers" in func_chunk.content

    class_chunk = next(c for c in chunks if c.kind == "class")
    assert "Calculator" in class_chunk.chunk_id
    assert "class Calculator" in class_chunk.content


def test_chunk_file_dispatch() -> None:
    code = "def sample(): pass"
    ast_chunks = chunk_file("module.py", code, strategy="ast")
    assert any(c.kind == "function" for c in ast_chunks)

    ts_chunks = chunk_file("module.py", code, strategy="treesitter")
    assert any(c.kind == "function" for c in ts_chunks)

    md_chunks = chunk_file("README.md", "# Title\nBody\n## Sub\nMore\n", strategy="ast")
    assert len(md_chunks) == 2

    fixed_chunks = chunk_file("module.py", code, strategy="fixed")
    assert all(c.kind == "fixed" for c in fixed_chunks)
