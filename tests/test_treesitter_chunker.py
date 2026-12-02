"""Unit tests for multi-language Tree-sitter syntax chunker and fallbacks."""

from __future__ import annotations

from dataclasses import dataclass
from unittest.mock import patch

from retrieval.treesitter_chunker import (
    _default_parser_factory,
    chunk_with_treesitter,
    detect_language,
)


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
    assert detect_language("frontend/src/api.ts") == "typescript"
    assert detect_language("frontend/src/App.tsx") == "tsx"
    assert detect_language("docs/README.md") == "markdown"
    assert detect_language("Cargo.toml") is None


def test_default_parser_factory_distinguishes_tsx_and_typescript() -> None:
    called: list[str] = []

    class _FakeTSMod:
        @staticmethod
        def language_typescript() -> str:
            called.append("typescript")
            return "ts_grammar"

        @staticmethod
        def language_tsx() -> str:
            called.append("tsx")
            return "tsx_grammar"

    class _FakeTS:
        @staticmethod
        def Language(grammar: str) -> str:
            return grammar

        @staticmethod
        def Parser(lang: str) -> _StubParser:
            return _StubParser(_StubTree(_StubNode(lang, (0, 0), (0, 0), [])))

    import builtins

    real_import = builtins.__import__

    def fake_import(name: str, *args: object, **kwargs: object) -> object:
        if name == "tree_sitter":
            return _FakeTS
        if name == "tree_sitter_typescript":
            return _FakeTSMod
        return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

    with patch("builtins.__import__", side_effect=fake_import):
        assert _default_parser_factory("typescript") is not None
        assert _default_parser_factory("tsx") is not None

    assert called == ["typescript", "tsx"]


def test_chunk_with_mocked_treesitter_preserves_uncovered_and_variable_kinds() -> None:
    ts_code = (
        "import { foo } from './foo';\n"
        "\n"
        "const VERSION = '1.0';\n"
        "\n"
        "interface User {\n"
        "  id: number;\n"
        "}\n"
        "\n"
        "const buildUser = (id: number) => ({ id });\n"
        "\n"
        "export function greet(user: User): string {\n"
        "  return `Hello ${user.id}`;\n"
        "}\n"
    )
    tree = _StubTree(
        root_node=_StubNode(
            type="program",
            start_point=(0, 0),
            end_point=(12, 1),
            children=[
                _StubNode("lexical_declaration", (2, 0), (2, 22), []),
                _StubNode("interface_declaration", (4, 0), (6, 1), []),
                _StubNode(
                    "lexical_declaration",
                    (8, 0),
                    (8, 43),
                    [_StubNode("arrow_function", (8, 18), (8, 42), [])],
                ),
                _StubNode(
                    "export_statement",
                    (10, 0),
                    (12, 1),
                    [_StubNode("function_declaration", (10, 7), (12, 1), [])],
                ),
            ],
        )
    )
    chunks = chunk_with_treesitter(
        "web/user.tsx",
        ts_code,
        parser_factory=lambda lang: _StubParser(tree) if lang == "tsx" else None,
    )
    # Line 1 import is preserved as uncovered module_block + 4 target nodes = 5 chunks
    assert len(chunks) == 5
    assert chunks[0].kind == "module_block"
    assert "import { foo }" in chunks[0].content
    assert chunks[1].kind == "module_block"  # const VERSION = '1.0'
    assert chunks[2].kind == "class"  # interface User
    assert chunks[3].kind == "function"  # const buildUser = () => ...
    assert chunks[4].kind == "function"  # export function greet


def test_markdown_fallback_ignores_fenced_comments_and_non_atx() -> None:
    py_code = "def alpha():\n    return 1\n\nclass Beta:\n    pass\n"
    py_chunks = chunk_with_treesitter("src/mod.py", py_code, parser_factory=lambda _: None)
    assert [c.kind for c in py_chunks] == ["function", "class"]

    md_doc = (
        "Intro line\n"
        "#not-a-heading\n"
        "# Setup\n"
        "```python\n"
        "    ```\n"
        "# comment inside code fence\n"
        "x = 1\n"
        "```\n"
        "## Usage\n"
        "~~~bash\n"
        "# another fence comment\n"
        "~~~\n"
    )
    md_chunks = chunk_with_treesitter("README.md", md_doc, parser_factory=lambda _: None)
    assert len(md_chunks) == 3
    assert "#not-a-heading" in md_chunks[0].content
    assert "# comment inside code fence" in md_chunks[1].content
    assert "## Usage" in md_chunks[2].content
    assert "# another fence comment" in md_chunks[2].content


def test_class_expression_and_all_uncovered_file() -> None:
    expr_code = "const MyClass = class {\n  method() {}\n};\n"
    expr_tree = _StubTree(
        root_node=_StubNode(
            type="program",
            start_point=(0, 0),
            end_point=(2, 2),
            children=[
                _StubNode(
                    "lexical_declaration",
                    (0, 0),
                    (2, 2),
                    [_StubNode("class", (0, 16), (2, 1), [])],
                )
            ],
        )
    )
    expr_chunks = chunk_with_treesitter(
        "expr.js",
        expr_code,
        parser_factory=lambda lang: _StubParser(expr_tree) if lang == "javascript" else None,
    )
    assert len(expr_chunks) == 1
    assert expr_chunks[0].kind == "class"

    # File with no target nodes at all should still produce module_block chunk(s)
    imports_only = "import { a } from './a';\nimport { b } from './b';\n"
    empty_tree = _StubTree(
        root_node=_StubNode(
            type="program",
            start_point=(0, 0),
            end_point=(1, 24),
            children=[_StubNode("import_statement", (0, 0), (0, 24), [])],
        )
    )
    uncovered_chunks = chunk_with_treesitter(
        "imports.ts",
        imports_only,
        parser_factory=lambda lang: _StubParser(empty_tree) if lang == "typescript" else None,
    )
    assert len(uncovered_chunks) == 1
    assert uncovered_chunks[0].kind == "module_block"
    assert uncovered_chunks[0].start_line == 1
    assert uncovered_chunks[0].end_line == 2


def test_classification_nested_class_and_string_literal_function() -> None:
    js_code = (
        'const label = "function";\n'
        "function outer() {\n"
        "  class Inner {}\n"
        "  return new Inner();\n"
        "}\n"
        "export function exportedOuter() {\n"
        "  class Nested {}\n"
        "  return Nested;\n"
        "}\n"
    )
    tree = _StubTree(
        root_node=_StubNode(
            type="program",
            start_point=(0, 0),
            end_point=(8, 1),
            children=[
                _StubNode("lexical_declaration", (0, 0), (0, 25), []),
                _StubNode(
                    "function_declaration",
                    (1, 0),
                    (4, 1),
                    [_StubNode("class_declaration", (2, 2), (2, 16), [])],
                ),
                _StubNode(
                    "export_statement",
                    (5, 0),
                    (8, 1),
                    [
                        _StubNode(
                            "function_declaration",
                            (5, 7),
                            (8, 1),
                            [_StubNode("class_declaration", (6, 2), (6, 17), [])],
                        )
                    ],
                ),
            ],
        )
    )
    chunks = chunk_with_treesitter(
        "app.js",
        js_code,
        parser_factory=lambda lang: _StubParser(tree) if lang == "javascript" else None,
    )
    assert [c.kind for c in chunks] == ["module_block", "function", "function"]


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
