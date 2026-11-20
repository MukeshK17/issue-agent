"""Offline unit tests for query expansion and traceback symbol extraction."""

from __future__ import annotations

from retrieval.query_expansion import (
    expand_query,
    extract_traceback_symbols,
)


def test_extract_traceback_symbols_empty() -> None:
    assert extract_traceback_symbols("") == []
    assert extract_traceback_symbols("Just a normal feature request without errors.") == []


def test_extract_traceback_symbols_standard() -> None:
    sample_traceback = """
    Traceback (most recent call last):
      File "/app/marimo/_ast/codegen.py", line 42, in generate_code
        result = visitor.visit(node)
      File "/app/marimo/_ast/visitor.py", line 15, in visit
        raise AttributeError("Missing attribute foo")
    AttributeError: Missing attribute foo
    """
    symbols = extract_traceback_symbols(sample_traceback)

    # Functions
    assert "generate_code" in symbols
    assert "visit" in symbols

    # Files and path stems
    assert "codegen.py" in symbols
    assert "codegen" in symbols
    assert "visitor.py" in symbols
    assert "_ast" in symbols

    # Exceptions
    assert "AttributeError" in symbols


def test_extract_traceback_symbols_backticks() -> None:
    text = "Error occurred when running `marimo.server.api.run()` on `slider_widget`."
    symbols = extract_traceback_symbols(text)

    assert "marimo.server.api.run" in symbols
    assert "server" in symbols
    assert "api" in symbols
    assert "slider_widget" in symbols


def test_expand_query_no_symbols() -> None:
    title = "Fix layout in sidebar"
    body = "The sidebar should collapse when button is pressed."
    expanded = expand_query(title, body)

    assert expanded == f"{title}\n{body}"


def test_expand_query_with_traceback() -> None:
    title = "Crash on save: KeyError"
    body = """
    File "marimo/save_handler.py", line 10, in handle_save
    KeyError: 'cell_id'
    """
    expanded = expand_query(title, body, boost_weight=2)

    assert "handle_save" in expanded
    assert "save_handler.py" in expanded
    assert "KeyError" in expanded
    # Check that repeated tokens appear multiple times in the expansion
    assert expanded.count("handle_save") >= 2


def test_expand_query_empty_inputs() -> None:
    assert expand_query("", "") == ""


def test_expand_query_zero_weight() -> None:
    title = "KeyError crash"
    body = "KeyError in runner"
    expanded = expand_query(title, body, boost_weight=0)
    assert expanded == f"{title}\n{body}"
