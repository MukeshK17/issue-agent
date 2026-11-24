"""Dense vector embeddings for code retrieval and hybrid search.

Defines SentenceTransformerEncoder conforming to the VectorEncoder protocol with
lazy loading, batch encoding, L2 normalization, and MockVectorEncoder for hermetic testing.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

from retrieval.hybrid import VectorEncoder

__all__ = ["MockVectorEncoder", "SentenceTransformerEncoder", "VectorEncoder"]


class SentenceTransformerEncoder:
    """Dense vector encoder using sentence-transformers with lazy initialization."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str | None = None,
        normalize_embeddings: bool = True,
        batch_size: int = 32,
        encode_fn: Callable[[list[str], bool], list[list[float]]] | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.normalize_embeddings = normalize_embeddings
        self.batch_size = batch_size
        self._encode_fn = encode_fn
        self._model: Any = None

    def _get_model(self) -> Any:
        if self._encode_fn is not None:
            return None
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]

                self._model = SentenceTransformer(self.model_name, device=self.device)
            except ImportError as err:
                raise ImportError(
                    "sentence-transformers is required for SentenceTransformerEncoder when no encode_fn is provided. "
                    "Install sentence-transformers or supply an encode_fn."
                ) from err
        return self._model

    def encode(
        self,
        texts: list[str],
        batch_size: int | None = None,
    ) -> list[list[float]]:
        """Encode a batch of texts into dense embedding vectors."""
        if not texts:
            return []
        effective_batch_size = batch_size if batch_size is not None else self.batch_size

        if self._encode_fn is not None:
            results = self._encode_fn(texts, self.normalize_embeddings)
            return [[float(val) for val in row] for row in results]

        model = self._get_model()
        embeddings = model.encode(
            texts,
            batch_size=effective_batch_size,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
        )
        return [[float(val) for val in row] for row in embeddings]

    def embed_query(self, query: str) -> list[float]:
        """Embed a single query string into a dense vector."""
        res = self.encode([query])
        return res[0] if res else []

    def embed_documents(
        self,
        docs: list[str],
        batch_size: int | None = None,
    ) -> list[list[float]]:
        """Embed multiple document texts into dense vectors."""
        if not docs:
            return []
        return self.encode(docs, batch_size=batch_size)


class MockVectorEncoder:
    """Deterministic dense vector encoder producing normalized pseudo-embeddings for tests."""

    def __init__(self, dim: int = 32, normalize: bool = True) -> None:
        self.dim = dim
        self.normalize = normalize

    def _hash_vector(self, text: str) -> list[float]:
        if not text:
            return [0.0] * self.dim
        vec = [0.0] * self.dim
        for i, char in enumerate(text):
            idx = (ord(char) + i) % self.dim
            vec[idx] += 1.0

        if self.normalize:
            norm = math.sqrt(sum(v * v for v in vec))
            if norm > 0.0:
                vec = [v / norm for v in vec]
        return vec

    def embed_query(self, query: str) -> list[float]:
        """Embed a single query string into a deterministic mock vector."""
        return self._hash_vector(query)

    def embed_documents(self, docs: list[str]) -> list[list[float]]:
        """Embed multiple documents into deterministic mock vectors."""
        return [self._hash_vector(doc) for doc in docs]
