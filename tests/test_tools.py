"""Unit tests for agent/tools.py."""

from pathlib import Path

import pytest

from agent.tools import (
    RepoInspector,
    ToolSecurityError,
    list_dir,
    read_file,
    search_code,
)


@pytest.fixture
def sample_sandbox(tmp_path: Path) -> Path:
    repo = tmp_path / "sample_repo"
    repo.mkdir()
    (repo / "src").mkdir()
    (repo / "src" / "main.py").write_text(
        "import sys\n\ndef calculate(a, b):\n    return a + b\n\ndef test():\n    pass\n",
        encoding="utf-8",
    )
    (repo / "README.md").write_text("# Sample Project\nA simple test repo.\n", encoding="utf-8")
    (repo / "binary.bin").write_bytes(b"\x00\x01\x02\xff")
    return repo


def test_read_file_full_and_range(sample_sandbox: Path) -> None:
    inspector = RepoInspector(sample_sandbox)
    full = inspector.read_file("src/main.py", with_line_numbers=False)
    assert "import sys" in full
    assert "def calculate(a, b):" in full

    numbered = inspector.read_file("src/main.py", start_line=3, end_line=4)
    lines = numbered.splitlines()
    assert len(lines) == 2
    assert "   3 | def calculate(a, b):" == lines[0]
    assert "   4 |     return a + b" == lines[1]


def test_read_file_edge_cases(sample_sandbox: Path) -> None:
    inspector = RepoInspector(sample_sandbox)
    assert inspector.read_file("src/main.py", start_line=100) == ""
    assert inspector.read_file("src/main.py", start_line=5, end_line=3) == ""

    with pytest.raises(FileNotFoundError):
        inspector.read_file("src/nonexistent.py")

    bin_res = inspector.read_file("binary.bin")
    assert "Binary or non-UTF-8 file" in bin_res


def test_search_code_substring_and_regex(sample_sandbox: Path) -> None:
    inspector = RepoInspector(sample_sandbox)
    res_sub = inspector.search_code("calculate")
    assert len(res_sub) == 1
    assert res_sub[0]["path"] == "src/main.py"
    assert res_sub[0]["line_number"] == 3
    assert res_sub[0]["line_content"] == "def calculate(a, b):"

    res_regex = inspector.search_code(r"def\s+\w+\(", is_regex=True)
    assert len(res_regex) == 2
    assert {r["line_number"] for r in res_regex} == {3, 6}


def test_search_code_empty_and_max_results(sample_sandbox: Path) -> None:
    inspector = RepoInspector(sample_sandbox)
    assert inspector.search_code("") == []
    assert inspector.search_code("unknown_token") == []

    limited = inspector.search_code("def", max_results=1)
    assert len(limited) == 1


def test_list_dir_structure(sample_sandbox: Path) -> None:
    inspector = RepoInspector(sample_sandbox)
    entries = inspector.list_dir("", max_depth=2)
    paths = {e["path"] for e in entries}
    assert "README.md" in paths
    assert "src" in paths
    assert "src/main.py" in paths

    with pytest.raises(NotADirectoryError):
        inspector.list_dir("README.md")


def test_security_path_traversal_prevention(sample_sandbox: Path) -> None:
    inspector = RepoInspector(sample_sandbox)
    with pytest.raises(ToolSecurityError, match="escapes repository root"):
        inspector.read_file("../outside.txt")

    with pytest.raises(ToolSecurityError, match="escapes repository root"):
        inspector.search_code("pattern", path_prefix="../../")

    with pytest.raises(ToolSecurityError, match="escapes repository root"):
        inspector.list_dir("../../")


def test_module_level_helpers() -> None:
    # Test reading README.md from the actual repo root
    content = read_file("README.md", start_line=1, end_line=2, with_line_numbers=False)
    assert len(content) > 0

    hits = search_code("marimo", path_prefix="configs", max_results=2)
    assert isinstance(hits, list)

    items = list_dir("configs", max_depth=1)
    assert any("marimo.toml" in i["path"] for i in items)
