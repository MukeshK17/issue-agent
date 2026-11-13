"""Information retrieval evaluation metrics for code localization benchmarks.

Computes Recall@k, HitRate@k, and Mean Reciprocal Rank (MRR).
"""

# Future feature hook: Add NDCG@k and Mean Average Precision (MAP) metrics


def recall_at_k(retrieved: list[str], ground_truth: list[str], k: int) -> float:
    """Proportion of ground truth relevant files present in the top-k retrieved files."""
    if not ground_truth:
        return 0.0
    top_k = set(retrieved[:k])
    gt_set = set(ground_truth)
    hits = len(top_k & gt_set)
    return hits / len(gt_set)


def hit_at_k(retrieved: list[str], ground_truth: list[str], k: int) -> float:
    """Binary hit indicator: 1.0 if at least one ground truth file is in top-k, else 0.0."""
    if not ground_truth:
        return 0.0
    top_k = set(retrieved[:k])
    gt_set = set(ground_truth)
    return 1.0 if (top_k & gt_set) else 0.0


def reciprocal_rank(retrieved: list[str], ground_truth: list[str]) -> float:
    """Reciprocal rank of the first relevant file in the retrieved list (1 / rank)."""
    gt_set = set(ground_truth)
    for idx, item in enumerate(retrieved, 1):
        if item in gt_set:
            return 1.0 / idx
    return 0.0
