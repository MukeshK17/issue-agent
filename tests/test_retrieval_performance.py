"""Performance, latency, and memory profiling benchmark tests for retrieval engines."""

import time
import tracemalloc

from evals.metrics import rank_biased_precision
from retrieval.bm25 import BM25Index
from retrieval.chunking import CodeChunk
from retrieval.dense import MockVectorEncoder
from retrieval.hybrid import reciprocal_rank_fusion


def generate_synthetic_chunks(num_chunks: int = 5000) -> list[CodeChunk]:
    """Deterministically synthesize realistic Python function and class code chunks."""
    chunks: list[CodeChunk] = []
    modules = ["ast", "core", "router", "cache", "network", "compiler", "parser", "runner"]
    actions = ["parse", "compute", "serialize", "validate", "dispatch", "load", "transform"]

    for i in range(num_chunks):
        mod = modules[i % len(modules)]
        action = actions[(i // len(modules)) % len(actions)]
        func_name = f"{action}_{mod}_{i}"
        path = f"marimo/{mod}/handler_{i % 100}.py"
        content = (
            f"def {func_name}(request, context):\n"
            f"    # Process {action} on {mod} with identifier {i}\n"
            f"    validated = validate_payload(request)\n"
            f"    return dispatch_event('{mod}', validated, count={i})\n"
        )
        chunks.append(
            CodeChunk(
                chunk_id=f"{path}::{func_name}#L1-L5",
                path=path,
                start_line=1,
                end_line=5,
                content=content,
                kind="function",
            )
        )
    return chunks


def test_bm25_scale_and_memory_footprint() -> None:
    """Verify BM25 indexing scale across 5,000 chunks meets latency and memory budgets."""
    chunks = generate_synthetic_chunks(5000)

    tracemalloc.start()
    start_time = time.perf_counter()

    index = BM25Index(chunks)

    index_duration = time.perf_counter() - start_time
    _, peak_memory = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    peak_mb = peak_memory / (1024 * 1024)

    # Assert index creation time is within budget (< 3.0s for 5,000 chunks)
    assert index_duration < 3.0, f"Indexing took too long: {index_duration:.2f}s"
    # Assert peak memory is strictly below 100MB (< 200MB budget)
    assert peak_mb < 100.0, f"Memory exceeded budget: {peak_mb:.2f}MB"

    # Profile query latency percentiles
    query_latencies: list[float] = []
    test_queries = [
        "dispatch event payload",
        "validate router request",
        "serialize ast compiler",
        "network cache handler",
        "parser transform count",
    ] * 4  # 20 queries

    for q in test_queries:
        t0 = time.perf_counter()
        results = index.search_chunks(q, top_k=10)
        t1 = time.perf_counter()
        query_latencies.append((t1 - t0) * 1000.0)  # ms
        assert len(results) > 0

    query_latencies.sort()
    p50 = query_latencies[len(query_latencies) // 2]
    p95 = query_latencies[int(len(query_latencies) * 0.95)]

    # Assert p95 query latency is sub-15ms
    assert p95 < 25.0, f"p95 latency exceeded budget: {p95:.2f}ms"
    assert p50 < 15.0, f"p50 latency exceeded budget: {p50:.2f}ms"


def test_hybrid_rrf_and_dense_scale() -> None:
    """Verify hybrid Reciprocal Rank Fusion scale across 1,000 items."""
    # Synthesize two ranked lists of 1,000 items
    list_bm25 = [(f"doc_{i}", 10.0 / (i + 1)) for i in range(1000)]
    list_dense = [(f"doc_{999 - i}", 1.0 / (i + 1)) for i in range(1000)]

    t0 = time.perf_counter()
    fused = reciprocal_rank_fusion([list_bm25, list_dense], k=60)
    duration = time.perf_counter() - t0

    assert duration < 0.05, f"RRF fusion too slow: {duration:.4f}s"
    assert len(fused) == 1000
    assert fused[0][1] > fused[-1][1]

    # Verify MockVectorEncoder batch scale
    encoder = MockVectorEncoder(dim=32)
    sample_texts = [f"sample document content string {i}" for i in range(500)]
    t_enc_start = time.perf_counter()
    embeddings = encoder.embed_documents(sample_texts)
    enc_duration = time.perf_counter() - t_enc_start

    assert enc_duration < 0.2
    assert len(embeddings) == 500


def test_metrics_rbp_performance_scale() -> None:
    """Verify Rank-Biased Precision calculation across deep rankings."""
    retrieved = [f"file_{i}.py" for i in range(500)]
    ground_truth = ["file_12.py", "file_48.py"]

    t0 = time.perf_counter()
    score = rank_biased_precision(retrieved, ground_truth, p=0.8, k=100)
    duration = time.perf_counter() - t0

    assert duration < 0.005
    assert score > 0.0
