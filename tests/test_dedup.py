"""Unit tests for semantic and overlap-based code chunk deduplication."""

from __future__ import annotations

import pytest

from retrieval.chunking import CodeChunk
from retrieval.dedup import (
    cosine_similarity,
    deduplicate_chunks,
    deduplicate_with_stats,
    jaccard_similarity,
    line_overlap_ratio,
    merge_overlapping_chunks,
    token_cosine_similarity,
)
from retrieval.dense import MockVectorEncoder


def test_similarity_metrics_basic() -> None:
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine_similarity([], [1.0]) == 0.0
    assert cosine_similarity([0.0, 0.0], [1.0, 1.0]) == 0.0

    a = "def compute_total_score(items): return sum(items)"
    b = "def compute_total_score(items): return sum(items)"
    c = "class NetworkClient: pass"

    assert jaccard_similarity(a, b) == pytest.approx(1.0)
    assert jaccard_similarity(a, c) < 0.3
    assert token_cosine_similarity(a, b) == pytest.approx(1.0)
    assert token_cosine_similarity(a, c) < 0.3


def test_line_overlap_and_merge() -> None:
    c1 = CodeChunk(
        chunk_id="a.py#L1-L4",
        path="a.py",
        start_line=1,
        end_line=4,
        content="line1\nline2\nline3\nline4\n",
        kind="fixed",
    )
    c2 = CodeChunk(
        chunk_id="a.py#L3-L6",
        path="a.py",
        start_line=3,
        end_line=6,
        content="line3\nline4\nline5\nline6\n",
        kind="fixed",
    )
    c3 = CodeChunk(
        chunk_id="b.py#L1-L4",
        path="b.py",
        start_line=1,
        end_line=4,
        content="other\n",
        kind="fixed",
    )

    assert line_overlap_ratio(c1, c2) == pytest.approx(0.5)
    assert line_overlap_ratio(c1, c3) == 0.0

    merged = merge_overlapping_chunks(c1, c2)
    assert merged.start_line == 1
    assert merged.end_line == 6
    assert merged.content == "line1\nline2\nline3\nline4\nline5\nline6\n"

    # Contained chunk
    inner = CodeChunk(
        chunk_id="a.py#L2-L3",
        path="a.py",
        start_line=2,
        end_line=3,
        content="line2\nline3\n",
        kind="fixed",
    )
    merged_inner = merge_overlapping_chunks(c1, inner)
    assert merged_inner.start_line == 1
    assert merged_inner.end_line == 4

    with pytest.raises(ValueError, match="different files"):
        merge_overlapping_chunks(c1, c3)


def test_deduplicate_chunks_overlap_and_cosine() -> None:
    chunks = [
        CodeChunk(
            chunk_id="mod.py#L1-L3",
            path="mod.py",
            start_line=1,
            end_line=3,
            content="def solve_issue(query):\n    tokens = tokenize(query)\n    return tokens\n",
            kind="fixed",
        ),
        CodeChunk(
            chunk_id="mod.py#L2-L4",
            path="mod.py",
            start_line=2,
            end_line=4,
            content="    tokens = tokenize(query)\n    return tokens\n# trailing\n",
            kind="fixed",
        ),
        CodeChunk(
            chunk_id="dup.py#L10-L15",
            path="dup.py",
            start_line=10,
            end_line=15,
            content="def solve_issue(query):\n    tokens = tokenize(query)\n    return tokens\n",
            kind="function",
        ),
        CodeChunk(
            chunk_id="other.py#L1-L2",
            path="other.py",
            start_line=1,
            end_line=2,
            content="class DatabaseConnection:\n    def close(self): pass\n",
            kind="class",
        ),
    ]

    kept, stats = deduplicate_with_stats(
        chunks,
        similarity_threshold=0.75,
        line_overlap_threshold=0.5,
        method="cosine",
    )
    assert stats.original_count == 4
    assert stats.final_count == 2
    assert stats.removed_count == 2
    assert stats.merged_count == 1
    assert kept[0].end_line == 4
    assert "# trailing" in kept[0].content
    assert kept[1].path == "other.py"


def test_deduplicate_chunks_jaccard_and_embedding() -> None:
    c1 = CodeChunk("f1.py#L1-L3", "f1.py", 1, 3, "def calculate_tax(amount): return amount * 0.2", "function")
    c2 = CodeChunk("f2.py#L1-L3", "f2.py", 1, 3, "def calculate_tax(amount): return amount * 0.2", "function")
    c3 = CodeChunk("f3.py#L1-L3", "f3.py", 1, 3, "def render_chart(series, labels): return plot(series)", "function")

    dedup_j = deduplicate_chunks([c1, c2, c3], method="jaccard", similarity_threshold=0.8)
    assert len(dedup_j) == 2

    encoder = MockVectorEncoder(dim=32)
    # Positional 6th argument compatibility check for encoder
    dedup_pos = deduplicate_chunks([c1, c2, c3], 0.9, 0.5, "embedding", True, encoder)
    assert len(dedup_pos) == 2

    dedup_e = deduplicate_chunks([c1, c2, c3], method="embedding", similarity_threshold=0.9, encoder=encoder)
    assert len(dedup_e) == 2


def test_deduplicate_edge_cases() -> None:
    assert deduplicate_chunks([]) == []
    c1 = CodeChunk("a.py#L1-L1", "a.py", 1, 1, "x = 1", "fixed")
    with pytest.raises(ValueError, match="Unsupported similarity method"):
        deduplicate_chunks([c1], method="unknown")
    with pytest.raises(ValueError, match="encoder must be provided"):
        deduplicate_chunks([c1], method="embedding", encoder=None)
    with pytest.raises(ValueError, match="similarity_threshold must be in"):
        deduplicate_chunks([c1], similarity_threshold=1.5)
    with pytest.raises(ValueError, match="line_overlap_threshold must be in"):
        deduplicate_chunks([c1], line_overlap_threshold=-0.1)


def test_disjoint_and_adjacent_boundaries() -> None:
    c1 = CodeChunk("f.py#L1-L2", "f.py", 1, 2, "a = 1\nb = 2\n", "fixed")
    c_adj = CodeChunk("f.py#L3-L4", "f.py", 3, 4, "c = 3\nd = 4\n", "fixed")
    c_disjoint = CodeChunk("f.py#L6-L7", "f.py", 6, 7, "e = 5\nf = 6\n", "fixed")

    # Even with line_overlap_threshold=0.0, disjoint chunks must NEVER merge
    kept_zero = deduplicate_chunks(
        [c1, c_disjoint],
        similarity_threshold=0.95,
        line_overlap_threshold=0.0,
        merge_adjacent=False,
    )
    assert len(kept_zero) == 2

    with pytest.raises(ValueError, match="Cannot merge disjoint chunks"):
        merge_overlapping_chunks(c1, c_disjoint)

    # Adjacent chunks only merge when merge_adjacent=True
    assert len(deduplicate_chunks([c1, c_adj], merge_adjacent=False)) == 2
    merged_adj = deduplicate_chunks([c1, c_adj], merge_adjacent=True)
    assert len(merged_adj) == 1
    assert merged_adj[0].start_line == 1
    assert merged_adj[0].end_line == 4
    assert "d = 4" in merged_adj[0].content


def test_multi_span_reconciliation_and_threshold_guard() -> None:
    # Span L1-L4 and L7-L10 are disjoint, then L3-L8 bridges them into L1-L10
    span_a = CodeChunk("f.py#L1-L4", "f.py", 1, 4, "l1\nl2\nl3\nl4\n", "fixed")
    span_b = CodeChunk("f.py#L7-L10", "f.py", 7, 10, "l7\nl8\nl9\nl10\n", "fixed")
    bridge = CodeChunk(
        "f.py#L3-L8",
        "f.py",
        3,
        8,
        "l3\nl4\nl5\nl6\nl7\nl8\n",
        "fixed",
    )

    kept, stats = deduplicate_with_stats(
        [span_a, span_b, bridge],
        similarity_threshold=0.99,
        line_overlap_threshold=0.25,
    )
    assert stats.final_count == 1
    assert kept[0].start_line == 1
    assert kept[0].end_line == 10
    assert "l10" in kept[0].content

    # High similarity + tiny 1-line overlap below line_overlap_threshold=0.5 should drop duplicate, NOT merge
    big_a = CodeChunk("g.py#L1-L10", "g.py", 1, 10, "alpha beta gamma " * 3, "fixed")
    big_b = CodeChunk("g.py#L10-L19", "g.py", 10, 19, "alpha beta gamma " * 3, "fixed")
    kept_low_ov, low_stats = deduplicate_with_stats(
        [big_a, big_b],
        similarity_threshold=0.8,
        line_overlap_threshold=0.5,
    )
    assert low_stats.final_count == 1
    assert low_stats.merged_count == 0
    assert kept_low_ov[0].end_line == 10


def test_embedding_refresh_after_merge() -> None:
    class _TrackingEncoder:
        def __init__(self) -> None:
            self.calls: list[list[str]] = []

        def embed_query(self, query: str) -> list[float]:
            return self.embed_documents([query])[0]

        def embed_documents(self, docs: list[str]) -> list[list[float]]:
            self.calls.append(docs)
            vectors: list[list[float]] = []
            for d in docs:
                if "secret_tail" in d:
                    vectors.append([0.0, 1.0])
                else:
                    vectors.append([1.0, 0.0])
            return vectors

    c1 = CodeChunk("x.py#L1-L2", "x.py", 1, 2, "head_one\nhead_two\n", "fixed")
    c2 = CodeChunk("x.py#L2-L3", "x.py", 2, 3, "head_two\nsecret_tail\n", "fixed")
    c3 = CodeChunk("other.py#L1-L1", "other.py", 1, 1, "secret_tail\n", "fixed")

    enc = _TrackingEncoder()
    kept = deduplicate_chunks(
        [c1, c2, c3],
        method="embedding",
        similarity_threshold=0.95,
        line_overlap_threshold=0.5,
        encoder=enc,
    )
    # c1 + c2 merged -> re-embedded with "secret_tail" -> c3 matches refreshed vector and is dropped
    assert len(kept) == 1
    assert "secret_tail" in kept[0].content
    assert len(enc.calls) == 2

