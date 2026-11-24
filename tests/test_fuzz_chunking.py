"""Property-based fuzz testing for retrieval chunker and tokenizer using Hypothesis."""

from hypothesis import given, settings
from hypothesis import strategies as st

from retrieval.chunking import (
    CodeChunk,
    chunk_ast_python,
    chunk_file,
    chunk_fixed_window,
)
from retrieval.tokenizer import split_identifier, tokenize


@settings(max_examples=50, deadline=None)
@given(text=st.text())
def test_fuzz_split_identifier_never_crashes(text: str) -> None:
    parts = split_identifier(text)
    assert isinstance(parts, list)
    for p in parts:
        assert isinstance(p, str)
        assert len(p) > 0
        assert p == p.lower()


@settings(max_examples=50, deadline=None)
@given(text=st.text(), remove_stopwords=st.booleans())
def test_fuzz_tokenize_never_crashes(text: str, remove_stopwords: bool) -> None:
    tokens = tokenize(text, remove_stopwords=remove_stopwords)
    assert isinstance(tokens, list)
    for tok in tokens:
        assert isinstance(tok, str)
        assert len(tok) > 1
        assert tok == tok.lower()


@settings(max_examples=50, deadline=None)
@given(
    path=st.text(min_size=1).filter(lambda s: "\x00" not in s),
    content=st.text(),
    window_lines=st.integers(min_value=1, max_value=100),
    overlap_lines=st.integers(min_value=0, max_value=50),
)
def test_fuzz_chunk_fixed_window(
    path: str,
    content: str,
    window_lines: int,
    overlap_lines: int,
) -> None:
    chunks = chunk_fixed_window(
        path=path,
        content=content,
        window_lines=window_lines,
        overlap_lines=overlap_lines,
    )
    assert isinstance(chunks, list)
    for c in chunks:
        assert isinstance(c, CodeChunk)
        assert c.start_line <= c.end_line
        assert c.path == path
        assert c.kind == "fixed"


@settings(max_examples=50, deadline=None)
@given(content=st.text())
def test_fuzz_chunk_ast_python_safe_fallback(content: str) -> None:
    path = "example/fuzz.py"
    chunks = chunk_ast_python(path, content)
    assert isinstance(chunks, list)
    for c in chunks:
        assert isinstance(c, CodeChunk)
        assert c.start_line <= c.end_line
        assert c.path == path


@settings(max_examples=50, deadline=None)
@given(
    filename=st.sampled_from(["mod.py", "script.sh", "data.json", "config.toml"]),
    content=st.text(),
    strategy=st.sampled_from(["ast", "fixed"]),
)
def test_fuzz_chunk_file_dispatcher(filename: str, content: str, strategy: str) -> None:
    chunks = chunk_file(filename, content, strategy=strategy)
    assert isinstance(chunks, list)
    for c in chunks:
        assert isinstance(c, CodeChunk)
        assert c.path == filename
