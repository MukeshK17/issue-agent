"""Unified hybrid retrieval pipeline uniting BM25, dense search, RRF, PRF, dedup, and reranking.

Orchestrates multi-stage code retrieval:
1. Initial sparse BM25 + optional dense vector search.
2. Optional Pseudo-Relevance Feedback (PRF) query expansion and second-pass search.
3. Reciprocal Rank Fusion (RRF) over ranked candidate lists.
4. Semantic & overlap deduplication (`deduplicate_chunks`).
5. Cross-encoder / lexical reranking to top-k `ScoredChunk` results.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from retrieval.bm25 import BM25Index
from retrieval.chunking import CodeChunk
from retrieval.dedup import cosine_similarity, deduplicate_chunks
from retrieval.hybrid import VectorEncoder, reciprocal_rank_fusion
from retrieval.prf import PseudoRelevanceFeedback
from retrieval.reranker import Reranker, ScoredChunk


@dataclass(frozen=True)
class RetrievalPipelineConfig:
    """Configuration for multi-stage hybrid retrieval."""

    sparse_top_k: int = 20
    dense_top_k: int = 20
    rrf_k: int = 60
    use_prf: bool = True
    prf_feedback_k: int = 3
    prf_num_terms: int = 3
    use_dedup: bool = True
    dedup_similarity_threshold: float = 0.8
    dedup_overlap_threshold: float = 0.5
    final_top_k: int = 5


@dataclass
class RetrievalPipelineResult:
    """Structured output of a unified retrieval pipeline query."""

    query: str
    expanded_query: str
    results: list[ScoredChunk] = field(default_factory=list)
    candidate_count_before_dedup: int = 0
    candidate_count_after_dedup: int = 0


class HybridRetrievalPipeline:
    """Composable multi-stage code retrieval orchestrator."""

    def __init__(
        self,
        chunks: list[CodeChunk],
        encoder: VectorEncoder | None = None,
        reranker: Reranker | None = None,
        config: RetrievalPipelineConfig | None = None,
    ) -> None:
        self.chunks = list(chunks)
        self.config = config or RetrievalPipelineConfig()
        self.encoder = encoder
        self.reranker = reranker
        self.bm25 = BM25Index(self.chunks)
        self._chunk_by_id: dict[str, CodeChunk] = {c.chunk_id: c for c in self.chunks}
        self._doc_embeddings: list[list[float]] = (
            self.encoder.embed_documents([c.content for c in self.chunks])
            if self.encoder is not None and self.chunks
            else []
        )

    def _dense_search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        if self.encoder is None or not self._doc_embeddings:
            return []
        q_emb = self.encoder.embed_query(query)
        scored = [
            (self.chunks[idx].chunk_id, cosine_similarity(q_emb, doc_emb))
            for idx, doc_emb in enumerate(self._doc_embeddings)
        ]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
    ) -> RetrievalPipelineResult:
        """Execute full retrieval pipeline and return top-k ScoredChunk results."""
        effective_top_k = top_k if top_k is not None else self.config.final_top_k
        if not self.chunks or not query.strip() or effective_top_k <= 0:
            return RetrievalPipelineResult(query=query, expanded_query=query)

        # 1. Initial sparse BM25 search
        bm25_hits = self.bm25.search_chunks(query, top_k=self.config.sparse_top_k)
        sparse_ranked = [(chunk.chunk_id, score) for chunk, score in bm25_hits]
        ranked_lists: list[list[tuple[str, float]]] = [sparse_ranked]

        # 2. Optional PRF query expansion + second-pass BM25
        expanded_query = query
        if self.config.use_prf and bm25_hits:
            prf = PseudoRelevanceFeedback(num_terms=self.config.prf_num_terms)
            feedback_docs = [chunk.content for chunk, _ in bm25_hits[: self.config.prf_feedback_k]]
            expanded_query = prf.expand(query, feedback_docs)
            if expanded_query != query:
                prf_hits = self.bm25.search_chunks(
                    expanded_query, top_k=self.config.sparse_top_k
                )
                ranked_lists.append([(chunk.chunk_id, score) for chunk, score in prf_hits])

        # 3. Optional dense vector search
        dense_ranked = self._dense_search(expanded_query, top_k=self.config.dense_top_k)
        if dense_ranked:
            ranked_lists.append(dense_ranked)

        # 4. Reciprocal Rank Fusion
        fused = reciprocal_rank_fusion(ranked_lists, k=self.config.rrf_k)
        fused_scores = dict(fused)
        ordered_candidates = [
            self._chunk_by_id[cid] for cid, _ in fused if cid in self._chunk_by_id
        ]
        before_dedup = len(ordered_candidates)

        # 5. Deduplication
        if self.config.use_dedup and ordered_candidates:
            deduped = deduplicate_chunks(
                ordered_candidates,
                similarity_threshold=self.config.dedup_similarity_threshold,
                line_overlap_threshold=self.config.dedup_overlap_threshold,
            )
        else:
            deduped = ordered_candidates
        after_dedup = len(deduped)

        # 6. Reranking (or RRF score preservation if no reranker provided)
        if self.reranker is not None and deduped:
            final_results = self.reranker.rerank(
                expanded_query,
                deduped,
                top_k=effective_top_k,
            )
        else:
            final_results = [
                ScoredChunk(chunk=c, score=fused_scores.get(c.chunk_id, 0.0))
                for c in deduped[:effective_top_k]
            ]

        return RetrievalPipelineResult(
            query=query,
            expanded_query=expanded_query,
            results=final_results,
            candidate_count_before_dedup=before_dedup,
            candidate_count_after_dedup=after_dedup,
        )
