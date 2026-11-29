"""Pseudo-relevance feedback (PRF) query expansion for code retrieval.

Implements Rocchio / term frequency relevance feedback to extract salient discriminant
terms from top-k retrieved code chunks and augment the initial search query.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

from retrieval.tokenizer import STOPWORDS, tokenize


class PseudoRelevanceFeedback:
    """Extracts top expansion terms from feedback documents to boost retrieval recall."""

    def __init__(
        self,
        num_terms: int = 3,
        alpha: float = 1.0,
        beta: float = 0.75,
        min_term_len: int = 3,
    ) -> None:
        self.num_terms = max(1, num_terms)
        self.alpha = alpha
        self.beta = beta
        self.min_term_len = max(1, min_term_len)

    def extract_feedback_terms(
        self,
        query: str,
        feedback_docs: Sequence[str],
    ) -> list[tuple[str, float]]:
        """Score and return top candidate expansion terms from feedback documents.

        Args:
            query: Original user query or issue description.
            feedback_docs: Text contents of the top-k retrieved documents/chunks.

        Returns:
            List of (term, score) tuples sorted in descending order of relevance.
        """
        if not feedback_docs:
            return []

        query_tokens = set(tokenize(query, remove_stopwords=True))
        term_scores: dict[str, float] = {}
        total_docs = len(feedback_docs)

        # Count document frequencies and term frequencies within the feedback set
        doc_frequencies: Counter[str] = Counter()
        doc_term_counts: list[Counter[str]] = []

        for doc in feedback_docs:
            tokens = [t for t in tokenize(doc, remove_stopwords=True) if len(t) >= self.min_term_len]
            counts = Counter(tokens)
            doc_term_counts.append(counts)
            for t in counts:
                doc_frequencies[t] += 1

        for term, df in doc_frequencies.items():
            # Exclude stopwords and terms already present in the initial query
            if term in STOPWORDS or term in query_tokens:
                continue

            # Rocchio-style feedback scoring: TF weight scaled by feedback document frequency
            tf_sum = sum(math.log1p(counts[term]) for counts in doc_term_counts if term in counts)
            # Inverse document ratio within the feedback set
            doc_ratio = df / total_docs
            score = self.beta * (tf_sum / total_docs) * (1.0 + doc_ratio)
            term_scores[term] = score

        # Sort descending by score, breaking ties alphabetically for determinism
        sorted_terms = sorted(term_scores.items(), key=lambda item: (-item[1], item[0]))
        return sorted_terms[: self.num_terms]

    def expand(
        self,
        query: str,
        feedback_docs: Sequence[str],
    ) -> str:
        """Return expanded query text incorporating top feedback terms.

        Args:
            query: Original user query string.
            feedback_docs: Sequence of retrieved document strings.

        Returns:
            Expanded query string containing original query and feedback terms.
        """
        if not query.strip():
            return ""

        terms = self.extract_feedback_terms(query, feedback_docs)
        if not terms:
            return query.strip()

        expansion_str = " ".join(t[0] for t in terms)
        return f"{query.strip()} {expansion_str}".strip()


def expand_query_prf(
    query: str,
    feedback_docs: Sequence[str],
    num_terms: int = 3,
    min_term_len: int = 3,
) -> tuple[str, list[tuple[str, float]]]:
    """Helper function to expand query and return expansion terms."""
    prf = PseudoRelevanceFeedback(num_terms=num_terms, min_term_len=min_term_len)
    terms = prf.extract_feedback_terms(query, feedback_docs)
    expanded = prf.expand(query, feedback_docs)
    return expanded, terms
