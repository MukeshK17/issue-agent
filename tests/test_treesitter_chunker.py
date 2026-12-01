"""Unit tests for multi-language Tree-sitter syntax chunker and fallbacks."""

from __future__ import annotations

from dataclasses import dataclass

from retrieval.treesitter_chunker import chunk_with_treesitter, detect_language


@dataclass
class _StubNode:
    type: str
    start_point: tuple[int, int]
    end_point: tuple[int, int]
    children: list[_StubNode]


@dataclass
class _StubTree:
    root_node: _StubNode


class _StubParser:
    def __init__(self, tree: _StubTree) -> None:
        self._tree = tree

    def parse(self, source: bytes) -> _StubTree:
        assert isinstance(source, bytes)
        return self._tree


def test_detect_language_mappings() -> None:
    assert detect_language("marimo/app.py") == "python"
    assert detect_language("frontend/src/index.js") == "javascript"
    assert detect_language("frontend/src/App.tsx") == "typescript"
    assert detect_language("docs/README.md") == "markdown"
    assert detect_language("Cargo.toml") is None


def test_chunk_with_mocked_treesitter_ts_and_js() -> None:
    ts_code = (
        "interface User {\n"
        "  id: number;\n"
        "}\n"
        "\n"
        "export function greet(user: User): string {\n"
        "  return `Hello ${user.id}`;\n"
        "}\n"
    )
    tree = _StubTree(
        root_node=_StubNode(
            type="program",
            start_point=(0, 0),
            end_point=(6, 1),
            children=[
                _StubNode("interface_declaration", (0, 0), (2, 1), []),
                _StubNode("export_statement", (4, 0), (6, 1), []),
            ],
        )
    )
    chunks = chunk_with_treesitter(
        "web/user.ts",
        ts_code,
        parser_factory=lambda lang: _StubParser(tree) if lang == "typescript" else None,
    )
    assert len(chunks) == 2
    assert chunks[0].kind == "class"
    assert "interface User" in chunks[0].content
    assert chunks[0].start_line == 1
    assert chunks[0].end_line == 3
    assert "export function greet" in chunks[1].content


def test_chunk_python_and_markdown_fallback_without_treesitter() -> None:
    py_code = "def alpha():\n    return 1\n\nclass Beta:\n    pass\n"
    py_chunks = chunk_with_treesitter("src/mod.py", py_code, parser_factory=lambda _: None)
    assert [c.kind for c in py_chunks] == ["function", "class"]

    md_doc = "Intro line\n# Setup\nInstall deps\n## Usage\nRun cli\n"
    md_chunks = chunk_with_treesitter("README.md", md_doc, parser_factory=lambda _: None)
    assert len(md_chunks) == 3
    assert "Intro line" in md_chunks[0].content
    assert "# Setup" in md_chunks[1].content
    assert "## Usage" in md_chunks[2].content


def test_chunk_js_fixed_window_fallback_and_error_recovery() -> None:
    js_code = "\n".join(f"const x{i} = {i};" for i in range(60))

    class _FailingParser:
        def parse(self, source: bytes) -> _StubTree:
            raise RuntimeError(f"broken grammar ({len(source)})")

    chunks = chunk_with_treesitter(
        "app.js",
        js_code,
        window_lines=30,
        overlap_lines=5,
        parser_factory=lambda _: _FailingParser(),
    )
    assert len(chunks) >= 2
    assert all(c.kind == "fixed" for c in chunks)
    assert chunk_with_treesitter("empty.ts", "   ") == []
    assert chunk_with_treesitter("notes.txt", "plain text line\n")
