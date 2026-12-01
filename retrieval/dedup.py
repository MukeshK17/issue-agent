"""Semantic and overlap-based code chunk deduplication.

Filters near-duplicate and overlapping retrieved code chunks using token cosine
similarity, Jaccard overlap, dense vector cosine similarity, and file line-span
merging to reduce prompt token consumption while maintaining coverage.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from retrieval.chunking import CodeChunk
from retrieval.hybrid import VectorEncoder
from retrieval.tokenizer import tokenize


@dataclass(frozen=True)
class DeduplicationStats:
    """Summary metrics from chunk deduplication."""

    original_count: int
    final_count: int
    removed_count: int
    merged_count: int


def _tokens_for_similarity(text: str) -> list[str]:
    tokens = tokenize(text, remove_stopwords=True)
    if not tokens:
        tokens = [t.lower() for t in text.split() if t.strip()]
    return tokens


def jaccard_similarity(text_a: str, text_b: str) -> float:
    """Compute token-set Jaccard similarity between two code snippets."""
    set_a = set(_tokens_for_similarity(text_a))
    set_b = set(_tokens_for_similarity(text_b))
    if not set_a and not set_b:
        return 1.0 if text_a.strip() == text_b.strip() else 0.0
    if not set_a or not set_b:
        return 0.0
    union_len = len(set_a | set_b)
    return len(set_a & set_b) / union_len if union_len else 0.0


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two numeric vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def token_cosine_similarity(text_a: str, text_b: str) -> float:
    """Compute cosine similarity over normalized identifier frequency vectors."""
    counts_a = Counter(_tokens_for_similarity(text_a))
    counts_b = Counter(_tokens_for_similarity(text_b))
    if not counts_a and not counts_b:
        return 1.0 if text_a.strip() == text_b.strip() else 0.0
    if not counts_a or not counts_b:
        return 0.0

    shared = set(counts_a) & set(counts_b)
    dot = sum(counts_a[t] * counts_b[t] for t in shared)
    norm_a = math.sqrt(sum(v * v for v in counts_a.values()))
    norm_b = math.sqrt(sum(v * v for v in counts_b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def line_overlap_ratio(chunk_a: CodeChunk, chunk_b: CodeChunk) -> float:
    """Compute fraction of lines overlapped between two chunks from the same file."""
    if chunk_a.path != chunk_b.path:
        return 0.0
    overlap_start = max(chunk_a.start_line, chunk_b.start_line)
    overlap_end = min(chunk_a.end_line, chunk_b.end_line)
    if overlap_end < overlap_start:
        return 0.0
    overlap_lines = overlap_end - overlap_start + 1
    len_a = max(1, chunk_a.end_line - chunk_a.start_line + 1)
    len_b = max(1, chunk_b.end_line - chunk_b.start_line + 1)
    return overlap_lines / min(len_a, len_b)


def are_adjacent_chunks(chunk_a: CodeChunk, chunk_b: CodeChunk) -> bool:
    """Return True if two same-file chunks touch with zero gap and zero overlap."""
    if chunk_a.path != chunk_b.path:
        return False
    first, second = (
        (chunk_a, chunk_b) if chunk_a.start_line <= chunk_b.start_line else (chunk_b, chunk_a)
    )
    return first.end_line + 1 == second.start_line


def merge_overlapping_chunks(chunk_a: CodeChunk, chunk_b: CodeChunk) -> CodeChunk:
    """Merge two overlapping or strictly adjacent chunks from the same file without duplication."""
    if chunk_a.path != chunk_b.path:
        raise ValueError(f"Cannot merge chunks from different files: {chunk_a.path} vs {chunk_b.path}")

    first, second = (
        (chunk_a, chunk_b) if chunk_a.start_line <= chunk_b.start_line else (chunk_b, chunk_a)
    )

    if second.start_line > first.end_line + 1:
        raise ValueError(
            f"Cannot merge disjoint chunks from {first.path}: "
            f"L{first.start_line}-L{first.end_line} and L{second.start_line}-L{second.end_line}"
        )

    if second.end_line <= first.end_line:
        # Second chunk is entirely contained within the first
        return CodeChunk(
            chunk_id=first.chunk_id,
            path=first.path,
            start_line=first.start_line,
            end_line=first.end_line,
            content=first.content,
            kind=first.kind,
        )

    second_lines = second.content.splitlines(keepends=True)

    # Number of lines at the start of `second` already present in `first`
    overlap_count = max(0, first.end_line - second.start_line + 1)
    tail_lines = second_lines[overlap_count:]
    prefix = first.content
    if prefix and tail_lines and not prefix.endswith("\n"):
        prefix += "\n"
    merged_content = prefix + "".join(tail_lines)

    new_start = first.start_line
    new_end = second.end_line
    return CodeChunk(
        chunk_id=f"{first.path}#L{new_start}-L{new_end}",
        path=first.path,
        start_line=new_start,
        end_line=new_end,
        content=merged_content,
        kind=first.kind,
    )


def _should_merge_by_range(
    chunk_a: CodeChunk,
    chunk_b: CodeChunk,
    line_overlap_threshold: float,
    merge_adjacent: bool,
) -> bool:
    if chunk_a.path != chunk_b.path:
        return False
    if merge_adjacent and are_adjacent_chunks(chunk_a, chunk_b):
        return True
    overlap = line_overlap_ratio(chunk_a, chunk_b)
    return overlap > 0.0 and overlap >= line_overlap_threshold


def _compute_similarity(
    chunk_a: CodeChunk,
    chunk_b: CodeChunk,
    method: str,
    emb_a: list[float] | None = None,
    emb_b: list[float] | None = None,
) -> float:
    if method == "embedding":
        return cosine_similarity(emb_a or [], emb_b or [])
    if method == "jaccard":
        return jaccard_similarity(chunk_a.content, chunk_b.content)
    return token_cosine_similarity(chunk_a.content, chunk_b.content)


def deduplicate_chunks(
    chunks: list[CodeChunk],
    similarity_threshold: float = 0.7,
    line_overlap_threshold: float = 0.5,
    method: str = "cosine",
    merge_same_file: bool = True,
    encoder: VectorEncoder | None = None,
    merge_adjacent: bool = False,
) -> list[CodeChunk]:
    """Filter near-duplicates and merge overlapping same-file chunks in priority order.

    Args:
        chunks: Candidate CodeChunk objects sorted by retrieval score descending.
        similarity_threshold: Threshold in [0, 1] above which two chunks are duplicates.
        line_overlap_threshold: Minimum positive line overlap ratio in [0, 1] to merge same-file chunks.
        method: Similarity metric ('cosine', 'jaccard', or 'embedding').
        merge_same_file: Whether overlapping same-file chunks are merged into one span.
        encoder: Optional VectorEncoder used when method='embedding'.
        merge_adjacent: Whether strictly touching same-file chunks (gap=0) should also merge.

    Returns:
        Deduplicated list of CodeChunk objects preserving highest-priority order.
    """
    deduped, _ = deduplicate_with_stats(
        chunks=chunks,
        similarity_threshold=similarity_threshold,
        line_overlap_threshold=line_overlap_threshold,
        method=method,
        merge_same_file=merge_same_file,
        encoder=encoder,
        merge_adjacent=merge_adjacent,
    )
    return deduped


def deduplicate_with_stats(
    chunks: list[CodeChunk],
    similarity_threshold: float = 0.7,
    line_overlap_threshold: float = 0.5,
    method: str = "cosine",
    merge_same_file: bool = True,
    encoder: VectorEncoder | None = None,
    merge_adjacent: bool = False,
) -> tuple[list[CodeChunk], DeduplicationStats]:
    """Deduplicate chunks and return both filtered chunks and DeduplicationStats."""
    if not 0.0 <= similarity_threshold <= 1.0:
        raise ValueError(
            f"similarity_threshold must be in [0, 1], got {similarity_threshold}"
        )
    if not 0.0 <= line_overlap_threshold <= 1.0:
        raise ValueError(
            f"line_overlap_threshold must be in [0, 1], got {line_overlap_threshold}"
        )

    if method not in {"cosine", "jaccard", "embedding"}:
        raise ValueError(f"Unsupported similarity method: {method}")
    if method == "embedding" and encoder is None:
        raise ValueError("encoder must be provided when method='embedding'")

    if not chunks:
        return [], DeduplicationStats(original_count=0, final_count=0, removed_count=0, merged_count=0)

    candidate_embeddings: list[list[float]] = []
    if method == "embedding" and encoder is not None:
        candidate_embeddings = encoder.embed_documents([c.content for c in chunks])

    kept: list[CodeChunk] = []
    kept_embeddings: list[list[float]] = []
    merged_count = 0

    def _refresh_embedding(slot: int) -> None:
        if method == "embedding" and encoder is not None:
            kept_embeddings[slot] = encoder.embed_documents([kept[slot].content])[0]

    def _reconcile_kept(anchor: int) -> int:
        """Merge or drop any other kept chunks now overlapped/duplicated by kept[anchor]."""
        nonlocal merged_count
        changed = True
        while changed:
            changed = False
            i = 0
            while i < len(kept):
                if i == anchor:
                    i += 1
                    continue
                can_merge_range = _should_merge_by_range(
                    kept[anchor],
                    kept[i],
                    line_overlap_threshold=line_overlap_threshold,
                    merge_adjacent=merge_adjacent,
                )
                emb_a = kept_embeddings[anchor] if method == "embedding" else None
                emb_b = kept_embeddings[i] if method == "embedding" else None
                sim = _compute_similarity(kept[anchor], kept[i], method, emb_a, emb_b)

                if can_merge_range or sim >= similarity_threshold:
                    if merge_same_file and can_merge_range:
                        kept[anchor] = merge_overlapping_chunks(kept[anchor], kept[i])
                        merged_count += 1
                        _refresh_embedding(anchor)
                    kept.pop(i)
                    if method == "embedding":
                        kept_embeddings.pop(i)
                    if i < anchor:
                        anchor -= 1
                    changed = True
                    break
                i += 1
        return anchor

    for idx, candidate in enumerate(chunks):
        cand_emb = candidate_embeddings[idx] if method == "embedding" else None
        matched = False

        for k_pos, existing in enumerate(kept):
            can_merge_range = _should_merge_by_range(
                existing,
                candidate,
                line_overlap_threshold=line_overlap_threshold,
                merge_adjacent=merge_adjacent,
            )
            if can_merge_range:
                if merge_same_file:
                    kept[k_pos] = merge_overlapping_chunks(existing, candidate)
                    merged_count += 1
                    _refresh_embedding(k_pos)
                    _reconcile_kept(k_pos)
                matched = True
                break

            exist_emb = kept_embeddings[k_pos] if method == "embedding" else None
            sim = _compute_similarity(existing, candidate, method, exist_emb, cand_emb)

            if sim >= similarity_threshold:
                if merge_same_file and _should_merge_by_range(
                    existing,
                    candidate,
                    line_overlap_threshold=line_overlap_threshold,
                    merge_adjacent=merge_adjacent,
                ):
                    kept[k_pos] = merge_overlapping_chunks(existing, candidate)
                    merged_count += 1
                    _refresh_embedding(k_pos)
                    _reconcile_kept(k_pos)
                matched = True
                break

        if not matched:
            kept.append(candidate)
            if method == "embedding":
                kept_embeddings.append(cand_emb or [])

    stats = DeduplicationStats(
        original_count=len(chunks),
        final_count=len(kept),
        removed_count=len(chunks) - len(kept),
        merged_count=merged_count,
    )
    return kept, stats
