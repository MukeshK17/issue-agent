"""Hybrid dense-sparse retrieval interface and score fusion.

Provides Reciprocal Rank Fusion (RRF) and interfaces for combining lexical
BM25 rankings with dense vector embeddings.
"""

from collections import defaultdict
from typing import Protocol

# Future feature hook: Support dense vector models (e.g. OpenAI text-embedding-3, Voyage-code-3)


class VectorEncoder(Protocol):
    """Protocol for dense vector embedding models."""

    def embed_query(self, query: str) -> list[float]:
        ...

    def embed_documents(self, docs: list[str]) -> list[list[float]]:
        ...


def reciprocal_rank_fusion(
    ranked_lists: list[list[tuple[str, float]]],
    k: int = 60,
) -> list[tuple[str, float]]:
    """Combine multiple ranked lists using Reciprocal Rank Fusion (RRF).

    Score(d) = sum(1.0 / (k + rank_i(d))) for each list i where d appears.
    """
    rrf_scores: defaultdict[str, float] = defaultdict(float)

    for ranking in ranked_lists:
        for rank, (doc_id, _) in enumerate(ranking, 1):
            rrf_scores[doc_id] += 1.0 / (k + rank)

    sorted_docs = sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)
    return sorted_docs
