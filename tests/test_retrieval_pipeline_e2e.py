"""End-to-end hermetic unit tests for retrieval.pipeline unified retrieval."""

from __future__ import annotations

from retrieval.chunking import CodeChunk
from retrieval.dense import MockVectorEncoder
from retrieval.pipeline import HybridRetrievalPipeline, RetrievalPipelineConfig
from retrieval.reranker import MockReranker


def test_hybrid_retrieval_pipeline_full_stages() -> None:
    chunks = [
        CodeChunk(
            chunk_id="auth.py#L1-L5",
            path="auth.py",
            start_line=1,
            end_line=5,
            content="def verify_token(jwt_token):\n    return decode_jwt(jwt_token)\n",
            kind="function",
        ),
        CodeChunk(
            chunk_id="auth_dup.py#L1-L5",
            path="auth_dup.py",
            start_line=1,
            end_line=5,
            content="def verify_token(jwt_token):\n    return decode_jwt(jwt_token)\n",
            kind="function",
        ),
        CodeChunk(
            chunk_id="db.py#L10-L20",
            path="db.py",
            start_line=10,
            end_line=20,
            content="class DatabasePool:\n    def connect(self): pass\n",
            kind="class",
        ),
    ]

    pipeline = HybridRetrievalPipeline(
        chunks=chunks,
        encoder=MockVectorEncoder(dim=32),
        reranker=MockReranker(),
        config=RetrievalPipelineConfig(
            use_prf=True,
            use_dedup=True,
            dedup_similarity_threshold=0.85,
            final_top_k=2,
        ),
    )

    out = pipeline.retrieve("verify_token jwt_token fails")
    assert out.candidate_count_before_dedup >= out.candidate_count_after_dedup
    assert out.candidate_count_after_dedup == 2
    assert len(out.results) <= 2
    assert out.results[0].chunk.path in {"auth.py", "auth_dup.py"}


def test_hybrid_retrieval_pipeline_sparse_only_and_empty() -> None:
    chunks = [
        CodeChunk("a.py#L1-L2", "a.py", 1, 2, "def parse_yaml(text): pass", "function"),
    ]
    pipeline = HybridRetrievalPipeline(
        chunks=chunks,
        config=RetrievalPipelineConfig(use_prf=False, use_dedup=False),
    )
    out = pipeline.retrieve("parse_yaml", top_k=1)
    assert len(out.results) == 1
    assert out.results[0].chunk.path == "a.py"
    assert out.expanded_query == "parse_yaml"

    empty_pipe = HybridRetrievalPipeline(chunks=[])
    assert empty_pipe.retrieve("anything").results == []
    assert pipeline.retrieve("   ").results == []
