"""BM25 lexical ranking engine over code chunks and files.

Implements Okapi BM25 scoring with file-level aggregation for bug localization.
"""

import math
from collections import Counter, defaultdict
from typing import Literal

from retrieval.chunking import CodeChunk
from retrieval.tokenizer import tokenize

# Future feature hook: Support BM25+ / BM25L term frequency lower-bound shifts for long functions


class BM25Index:
    """In-memory inverted index and Okapi BM25 scoring model."""

    def __init__(
        self,
        chunks: list[CodeChunk],
        k1: float = 1.5,
        b: float = 0.75,
        delta: float = 0.0,
    ) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.delta = delta
        self.num_docs = len(chunks)

        # Inverted index: term -> list of (doc_index, term_frequency)
        self.doc_freq: Counter[str] = Counter()
        self.doc_lens: list[int] = []
        self.inverted_index: dict[str, list[tuple[int, int]]] = defaultdict(list)

        total_len = 0
        for idx, chunk in enumerate(chunks):
            tokens = tokenize(f"{chunk.path} {chunk.content}")
            doc_len = len(tokens)
            self.doc_lens.append(doc_len)
            total_len += doc_len

            term_counts = Counter(tokens)
            for term, count in term_counts.items():
                self.doc_freq[term] += 1
                self.inverted_index[term].append((idx, count))

        self.avg_doc_len = (total_len / self.num_docs) if self.num_docs > 0 else 1.0

    def idf(self, term: str) -> float:
        """Calculate inverse document frequency with Robertson-Spärck Jones smoothing."""
        df = self.doc_freq.get(term, 0)
        return math.log(((self.num_docs - df + 0.5) / (df + 0.5)) + 1.0)

    def search_chunks(
        self,
        query: str,
        top_k: int = 20,
    ) -> list[tuple[CodeChunk, float]]:
        """Rank code chunks against query text."""
        if self.num_docs == 0:
            return []

        q_terms = tokenize(query)
        if not q_terms:
            return []

        scores: defaultdict[int, float] = defaultdict(float)
        for term in set(q_terms):
            if term not in self.inverted_index:
                continue
            idf_val = self.idf(term)
            for doc_idx, tf in self.inverted_index[term]:
                doc_len = self.doc_lens[doc_idx]
                numerator = tf * (self.k1 + 1.0)
                denominator = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / self.avg_doc_len))
                scores[doc_idx] += idf_val * ((numerator / denominator) + self.delta)

        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        return [(self.chunks[idx], score) for idx, score in ranked[:top_k]]

    def rank_files(
        self,
        query: str,
        top_k: int = 10,
        aggregation: Literal["max", "sum"] = "max",
    ) -> list[tuple[str, float]]:
        """Aggregate chunk scores to rank files for a query."""
        chunk_results = self.search_chunks(query, top_k=max(50, top_k * 5))
        file_scores: defaultdict[str, float] = defaultdict(float)

        for chunk, score in chunk_results:
            if aggregation == "max":
                file_scores[chunk.path] = max(file_scores[chunk.path], score)
            else:  # sum
                file_scores[chunk.path] += score

        ranked_files = sorted(file_scores.items(), key=lambda item: item[1], reverse=True)
        return ranked_files[:top_k]
