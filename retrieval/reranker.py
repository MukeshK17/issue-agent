"""Cross-encoder candidate reranker for two-stage code retrieval.

Provides a protocol for reranking top-k candidate chunks, a CrossEncoderReranker
with lazy model loading, and a deterministic MockReranker for hermetic offline testing.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from retrieval.chunking import CodeChunk
from retrieval.tokenizer import tokenize


@dataclass(frozen=True)
class ScoredChunk:
    """A code chunk paired with its relevance score."""

    chunk: CodeChunk
    score: float


@runtime_checkable
class Reranker(Protocol):
    """Protocol for scoring and reranking candidate code chunks against a query."""

    def rerank(
        self,
        query: str,
        candidates: list[CodeChunk],
        top_k: int = 5,
    ) -> list[ScoredChunk]:
        """Rank candidates against query and return top-k highest scored chunks."""
        ...


class CrossEncoderReranker:
    """Two-stage cross-encoder reranker with lazy model initialization."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: str | None = None,
        score_fn: Callable[[list[tuple[str, str]]], list[float]] | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self._score_fn = score_fn
        self._model: Any = None

    def _get_model(self) -> Any:
        if self._score_fn is not None:
            return None
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder  # type: ignore[import-not-found]

                self._model = CrossEncoder(self.model_name, device=self.device)
            except ImportError as err:
                raise ImportError(
                    "sentence-transformers is required for CrossEncoderReranker when no custom score_fn is provided. "
                    "Install sentence-transformers or supply a score_fn."
                ) from err
        return self._model

    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Score (query, document) pairs using the model or score function."""
        if not pairs:
            return []
        if self._score_fn is not None:
            return [float(s) for s in self._score_fn(pairs)]
        model = self._get_model()
        scores = model.predict(pairs)
        return [float(s) for s in scores]

    def rerank(
        self,
        query: str,
        candidates: list[CodeChunk],
        top_k: int = 5,
    ) -> list[ScoredChunk]:
        """Score candidates against query and return top_k sorted by descending score."""
        if not candidates or top_k <= 0:
            return []

        pairs = [(query, c.content) for c in candidates]
        scores = self.score_pairs(pairs)

        scored = [
            ScoredChunk(chunk=c, score=s)
            for c, s in zip(candidates, scores, strict=True)
        ]
        scored.sort(key=lambda sc: (-sc.score, sc.chunk.chunk_id))
        return scored[:top_k]


class MockReranker:
    """Deterministic mock reranker scoring chunks by term overlap for hermetic testing."""

    def __init__(
        self,
        fixed_scores: dict[str, float] | None = None,
        score_multiplier: float = 1.0,
    ) -> None:
        self.fixed_scores = fixed_scores or {}
        self.score_multiplier = score_multiplier

    def rerank(
        self,
        query: str,
        candidates: list[CodeChunk],
        top_k: int = 5,
    ) -> list[ScoredChunk]:
        """Rank candidates based on fixed score overrides or token overlap count."""
        if not candidates or top_k <= 0:
            return []

        query_terms = set(tokenize(query, remove_stopwords=False))
        scored: list[ScoredChunk] = []
        for c in candidates:
            if c.chunk_id in self.fixed_scores:
                score = self.fixed_scores[c.chunk_id]
            else:
                chunk_terms = set(tokenize(c.content, remove_stopwords=False))
                overlap = len(query_terms & chunk_terms)
                score = float(overlap) * self.score_multiplier
            scored.append(ScoredChunk(chunk=c, score=score))

        scored.sort(key=lambda sc: (-sc.score, sc.chunk.chunk_id))
        return scored[:top_k]
