"""Unit tests for evals/metrics.py."""

from evals.metrics import hit_at_k, recall_at_k, reciprocal_rank


def test_recall_at_k() -> None:
    ground_truth = ["file_a.py", "file_b.py"]
    retrieved = ["file_a.py", "file_c.py", "file_d.py", "file_b.py"]

    # k=1: 1 hit out of 2 = 0.5
    assert recall_at_k(retrieved, ground_truth, 1) == 0.5
    # k=3: 1 hit out of 2 = 0.5
    assert recall_at_k(retrieved, ground_truth, 3) == 0.5
    # k=4: 2 hits out of 2 = 1.0
    assert recall_at_k(retrieved, ground_truth, 4) == 1.0
    # empty ground truth
    assert recall_at_k(retrieved, [], 5) == 0.0


def test_hit_at_k() -> None:
    ground_truth = ["file_b.py"]
    retrieved = ["file_a.py", "file_b.py", "file_c.py"]

    assert hit_at_k(retrieved, ground_truth, 1) == 0.0
    assert hit_at_k(retrieved, ground_truth, 2) == 1.0
    assert hit_at_k(retrieved, ground_truth, 5) == 1.0


def test_reciprocal_rank() -> None:
    ground_truth = ["target.py"]
    assert reciprocal_rank(["target.py", "other.py"], ground_truth) == 1.0
    assert reciprocal_rank(["first.py", "target.py"], ground_truth) == 0.5
    assert reciprocal_rank(["a.py", "b.py", "c.py", "target.py"], ground_truth) == 0.25
    assert reciprocal_rank(["a.py", "b.py"], ground_truth) == 0.0
