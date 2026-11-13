"""Unit tests for retrieval/hybrid.py."""

from retrieval.hybrid import reciprocal_rank_fusion


def test_reciprocal_rank_fusion() -> None:
    # List 1: BM25 lexical ranking
    list_bm25 = [("doc_a", 15.0), ("doc_b", 10.0), ("doc_c", 5.0)]
    # List 2: Dense vector ranking
    list_dense = [("doc_b", 0.95), ("doc_a", 0.85), ("doc_d", 0.70)]

    fused = reciprocal_rank_fusion([list_bm25, list_dense], k=60)
    fused_docs = [doc for doc, _ in fused]

    # Both doc_a and doc_b appeared in top 2 across both lists, so they should dominate top 2
    assert "doc_a" in fused_docs[:2]
    assert "doc_b" in fused_docs[:2]
    assert "doc_c" in fused_docs
    assert "doc_d" in fused_docs

    # Check score monotonicity
    scores = [score for _, score in fused]
    assert scores == sorted(scores, reverse=True)
