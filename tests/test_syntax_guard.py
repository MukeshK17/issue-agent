"""Offline unit tests for agent/syntax_guard.py."""

from __future__ import annotations

from pathlib import Path

from agent.syntax_guard import (
    check_file_syntax,
    check_patch_syntax,
    check_source_syntax,
)


def test_check_file_syntax_valid_python(tmp_path: Path) -> None:
    py_file = tmp_path / "valid.py"
    py_file.write_text("def hello(name: str) -> str:\n    return f'Hello {name}'\n", encoding="utf-8")

    is_valid, diag = check_file_syntax(py_file)
    assert is_valid is True
    assert diag is None


def test_check_file_syntax_syntax_error(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad_syntax.py"
    bad_file.write_text("def broken(\n    return 42\n", encoding="utf-8")

    is_valid, diag = check_file_syntax(bad_file)
    assert is_valid is False
    assert diag is not None
    assert "Syntax validation failed in bad_syntax.py" in diag
    assert "SyntaxError" in diag


def test_check_file_syntax_indentation_error(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad_indent.py"
    bad_file.write_text("def foo():\nprint('no indent')\n", encoding="utf-8")

    is_valid, diag = check_file_syntax(bad_file)
    assert is_valid is False
    assert diag is not None
    assert "IndentationError" in diag


def test_check_file_syntax_non_python_skipped(tmp_path: Path) -> None:
    md_file = tmp_path / "README.md"
    md_file.write_text("# Unparseable as Python def ()\n", encoding="utf-8")

    is_valid, diag = check_file_syntax(md_file)
    assert is_valid is True
    assert diag is None


def test_check_file_syntax_missing_file(tmp_path: Path) -> None:
    missing = tmp_path / "nonexistent.py"
    is_valid, diag = check_file_syntax(missing)
    assert is_valid is False
    assert diag is not None
    assert "File not found" in diag


def test_check_patch_syntax_all_valid(tmp_path: Path) -> None:
    f1 = tmp_path / "src" / "a.py"
    f2 = tmp_path / "docs" / "guide.md"
    f1.parent.mkdir(parents=True, exist_ok=True)
    f2.parent.mkdir(parents=True, exist_ok=True)
    f1.write_text("x = 10\n", encoding="utf-8")
    f2.write_text("docs\n", encoding="utf-8")

    is_valid, diag = check_patch_syntax(tmp_path, ["src/a.py", "docs/guide.md"])
    assert is_valid is True
    assert diag is None


def test_check_patch_syntax_detects_error(tmp_path: Path) -> None:
    f1 = tmp_path / "good.py"
    f2 = tmp_path / "broken.py"
    f1.write_text("a = 1\n", encoding="utf-8")
    f2.write_text("class 123:\n  pass\n", encoding="utf-8")

    is_valid, diag = check_patch_syntax(tmp_path, ["good.py", "broken.py"])
    assert is_valid is False
    assert diag is not None
    assert "broken.py" in diag


def test_check_source_syntax_valid() -> None:
    code = "def compute(x: int) -> int:\n    return x * 2\n"
    is_valid, diag = check_source_syntax(code, filename="<test_compute>")
    assert is_valid is True
    assert diag is None


def test_check_source_syntax_invalid() -> None:
    code = "def compute(x: int) -> int\n    return x * 2\n"
    is_valid, diag = check_source_syntax(code, filename="<test_compute>")
    assert is_valid is False
    assert diag is not None
    assert "Syntax validation failed in <test_compute>" in diag
    assert "SyntaxError" in diag


def test_ast_parse_suppresses_target_repo_syntax_warnings() -> None:
    import warnings

    from retrieval.chunking import chunk_ast_python

    code = 'def f():\n    return "\\s+"\n'.replace("\\\\", "\\")
    with warnings.catch_warnings():
        warnings.simplefilter("error", SyntaxWarning)
        ok, diag = check_source_syntax(code)
        chunks = chunk_ast_python("sample.py", code)
    assert ok is True
    assert diag is None
    assert len(chunks) == 1

