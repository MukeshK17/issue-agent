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


def rank_biased_precision(
    retrieved: list[str],
    ground_truth: list[str],
    p: float = 0.8,
    k: int = 10,
) -> float:
    """Rank-Biased Precision (RBP) modeling user persistence across ranked results.

    Args:
        retrieved: List of retrieved file identifiers in ranked order.
        ground_truth: Set of relevant ground-truth file identifiers.
        p: Persistence parameter representing probability user continues reading (0 < p < 1).
        k: Maximum evaluation depth.

    Returns:
        RBP score bounded between 0.0 and 1.0.
    """
    if not ground_truth or not retrieved or k <= 0 or not (0.0 < p < 1.0):
        return 0.0

    gt_set = set(ground_truth)
    total = 0.0
    for idx, item in enumerate(retrieved[:k]):
        if item in gt_set:
            total += p**idx

    return (1.0 - p) * total

