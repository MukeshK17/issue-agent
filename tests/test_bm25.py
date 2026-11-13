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
