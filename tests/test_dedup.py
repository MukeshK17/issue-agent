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
    dedup_e = deduplicate_chunks([c1, c2, c3], method="embedding", similarity_threshold=0.9, encoder=encoder)
    assert len(dedup_e) == 2


def test_deduplicate_edge_cases() -> None:
    assert deduplicate_chunks([]) == []
    c1 = CodeChunk("a.py#L1-L1", "a.py", 1, 1, "x = 1", "fixed")
    with pytest.raises(ValueError, match="Unsupported similarity method"):
        deduplicate_chunks([c1], method="unknown")
    with pytest.raises(ValueError, match="encoder must be provided"):
        deduplicate_chunks([c1], method="embedding", encoder=None)
