"""Unit tests for retrieval/bm25.py."""

from retrieval.bm25 import BM25Index
from retrieval.chunking import CodeChunk


def test_bm25_search_and_ranking() -> None:
    chunks = [
        CodeChunk(
            chunk_id="marimo/server/api.py#L1-L10",
            path="marimo/server/api.py",
            start_line=1,
            end_line=10,
            content="def handle_websocket_connect(session_id: str): pass",
            kind="function",
        ),
        CodeChunk(
            chunk_id="marimo/ast/visitor.py#L1-L10",
            path="marimo/ast/visitor.py",
            start_line=1,
            end_line=10,
            content="class ASTVisitor: def visit_variable_assignment(): pass",
            kind="class",
        ),
        CodeChunk(
            chunk_id="marimo/ui/table.py#L1-L10",
            path="marimo/ui/table.py",
            start_line=1,
            end_line=10,
            content="class DataTable: def render_rows(): pass",
            kind="class",
        ),
    ]

    index = BM25Index(chunks)

    # Query targeting websocket server
    results = index.search_chunks("websocket session connect", top_k=2)
    assert len(results) > 0
    top_chunk, score = results[0]
    assert top_chunk.path == "marimo/server/api.py"
    assert score > 0

    # File-level ranking
    file_ranks = index.rank_files("websocket session connect", top_k=2)
    assert len(file_ranks) > 0
    assert file_ranks[0][0] == "marimo/server/api.py"

    # Query targeting AST visitor
    ast_ranks = index.rank_files("AST visitor variable assignment", top_k=1)
    assert ast_ranks[0][0] == "marimo/ast/visitor.py"


def test_bm25_plus_delta_scoring() -> None:
    # A short chunk and a very long chunk both containing the target keyword
    short_chunk = CodeChunk(
        chunk_id="short.py#L1-L2",
        path="short.py",
        start_line=1,
        end_line=2,
        content="def search_target(): pass",
        kind="function",
    )
    long_chunk = CodeChunk(
        chunk_id="long.py#L1-L100",
        path="long.py",
        start_line=1,
        end_line=100,
        content="def search_target(): pass\n" + ("x = 1\n" * 200),
        kind="function",
    )

    chunks = [short_chunk, long_chunk]

    # Baseline Okapi BM25 (delta = 0.0)
    index_standard = BM25Index(chunks, delta=0.0)
    score_standard = {c.path: s for c, s in index_standard.search_chunks("search_target", top_k=2)}

    # BM25+ (delta = 1.0)
    index_plus = BM25Index(chunks, delta=1.0)
    score_plus = {c.path: s for c, s in index_plus.search_chunks("search_target", top_k=2)}

    # In BM25+, the score for the long document is shifted upwards by delta * idf
    assert score_plus["long.py"] > score_standard["long.py"]
    assert score_plus["short.py"] > score_standard["short.py"]

