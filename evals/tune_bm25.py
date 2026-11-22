"""BM25 hyperparameter grid search tool.

Optimizes k1 and b parameters over tasks/dev.json by caching corpus indices
and sweeping scoring parameters with zero redundant tokenization overhead.
Strictly prohibits evaluation against held-out test splits.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Any

# Ensure repo root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dataset.config import RepoConfig, load_config
from evals.metrics import hit_at_k, recall_at_k, reciprocal_rank
from retrieval.bm25 import BM25Index
from retrieval.chunking import CodeChunk, chunk_file
from retrieval.snapshot import get_repo_snapshot

DEV_SPLIT_PATH = Path("tasks/dev.json")
DEFAULT_K1_VALUES = [1.0, 1.2, 1.5, 1.8, 2.0]
DEFAULT_B_VALUES = [0.4, 0.5, 0.65, 0.75, 0.85]


def validate_tasks_path(tasks_path: Path | str) -> Path:
    """Ensure tasks path does not target held-out test set."""
    p = Path(tasks_path)
    if "test.json" in p.name:
        raise ValueError(
            "Evaluating on held-out test split (test.json) is strictly prohibited."
        )
    return p


def prepare_task_indices(
    tasks: list[dict[str, Any]],
    repo_path: Path,
    config: RepoConfig,
) -> list[tuple[dict[str, Any], BM25Index, str, list[str]]]:
    """Pre-build BM25 indices and queries for all evaluation tasks.

    Returns:
        List of tuples: (task_dict, index, query_text, ground_truth_files)
    """
    prepared = []
    for task in tasks:
        base_sha = task.get("base_sha", "")
        gt_files = task.get("source_files", [])
        if not gt_files:
            continue

        snapshot = get_repo_snapshot(
            repo_path=repo_path,
            commit_sha=base_sha,
            path_filter=config.is_python_source,
        )

        all_chunks: list[CodeChunk] = []
        for file_path, content in snapshot.items():
            all_chunks.extend(chunk_file(file_path, content, strategy="ast"))

        index = BM25Index(all_chunks)
        query = f"{task.get('issue_title', '')}\n{task.get('issue_body', '')}"
        prepared.append((task, index, query, gt_files))

    return prepared


def evaluate_grid_point(
    prepared_tasks: list[tuple[dict[str, Any], BM25Index, str, list[str]]],
    k1: float,
    b: float,
) -> dict[str, Any]:
    """Evaluate retrieval metrics for a specific (k1, b) combination."""
    if not prepared_tasks:
        return {
            "k1": k1,
            "b": b,
            "Recall@1": 0.0,
            "Recall@5": 0.0,
            "Recall@10": 0.0,
            "HitRate@1": 0.0,
            "HitRate@5": 0.0,
            "HitRate@10": 0.0,
            "MRR": 0.0,
            "score": 0.0,
        }

    r1_list: list[float] = []
    r5_list: list[float] = []
    r10_list: list[float] = []
    h1_list: list[float] = []
    h5_list: list[float] = []
    h10_list: list[float] = []
    mrr_list: list[float] = []

    for _task, index, query, gt_files in prepared_tasks:
        index.k1 = k1
        index.b = b

        ranked_files = [f for f, _ in index.rank_files(query, top_k=20)]
        r1_list.append(recall_at_k(ranked_files, gt_files, 1))
        r5_list.append(recall_at_k(ranked_files, gt_files, 5))
        r10_list.append(recall_at_k(ranked_files, gt_files, 10))
        h1_list.append(hit_at_k(ranked_files, gt_files, 1))
        h5_list.append(hit_at_k(ranked_files, gt_files, 5))
        h10_list.append(hit_at_k(ranked_files, gt_files, 10))
        mrr_list.append(reciprocal_rank(ranked_files, gt_files))

    n = len(prepared_tasks)
    rec10 = sum(r10_list) / n
    mrr = sum(mrr_list) / n

    # Composite optimization score: 0.6 * Recall@10 + 0.4 * MRR
    score = 0.6 * rec10 + 0.4 * mrr

    return {
        "k1": k1,
        "b": b,
        "Recall@1": round(sum(r1_list) / n, 4),
        "Recall@5": round(sum(r5_list) / n, 4),
        "Recall@10": round(rec10, 4),
        "HitRate@1": round(sum(h1_list) / n, 4),
        "HitRate@5": round(sum(h5_list) / n, 4),
        "HitRate@10": round(sum(h10_list) / n, 4),
        "MRR": round(mrr, 4),
        "score": round(score, 4),
    }


def run_grid_search(
    tasks_path: Path | str = DEV_SPLIT_PATH,
    repo_path: Path | None = None,
    k1_values: list[float] | None = None,
    b_values: list[float] | None = None,
    limit: int | None = None,
    config: RepoConfig | None = None,
    output_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Execute grid search across parameter candidates and rank results."""
    valid_tasks = validate_tasks_path(tasks_path)
    if not valid_tasks.is_file():
        raise FileNotFoundError(f"Tasks file not found: {valid_tasks}")

    if config is None:
        config = load_config()

    if repo_path is None:
        cfg_data_dir = Path(config.paths.data_dir)
        if (cfg_data_dir / ".git").exists():
            repo_path = cfg_data_dir
        elif (cfg_data_dir / config.repository.repo / ".git").exists():
            repo_path = cfg_data_dir / config.repository.repo
        else:
            repo_path = cfg_data_dir

    k1_list = k1_values or DEFAULT_K1_VALUES
    b_list = b_values or DEFAULT_B_VALUES

    tasks_data = json.loads(valid_tasks.read_text(encoding="utf-8"))
    if limit is not None:
        tasks_data = tasks_data[:limit]

    print(f"Pre-indexing {len(tasks_data)} tasks for BM25 parameter tuning...")
    prepared = prepare_task_indices(tasks_data, repo_path=repo_path, config=config)

    print(
        f"Sweeping {len(k1_list)} x {len(b_list)} = {len(k1_list) * len(b_list)} parameter combinations..."
    )
    results: list[dict[str, Any]] = []

    for k1, b in itertools.product(k1_list, b_list):
        point_metrics = evaluate_grid_point(prepared, k1=k1, b=b)
        results.append(point_metrics)

    # Sort descending by composite score
    results.sort(key=lambda x: (x["score"], x["Recall@10"], x["MRR"]), reverse=True)

    # Print top results
    print("\n================== BM25 GRID SEARCH RESULTS ==================")
    print(f"{'Rank':<5} {'k1':<6} {'b':<6} {'Recall@1':<10} {'Recall@10':<11} {'MRR':<8} {'Score':<8}")
    print("-" * 60)
    for rank, r in enumerate(results[:10], 1):
        print(
            f"{rank:<5} {r['k1']:<6.2f} {r['b']:<6.2f} "
            f"{r['Recall@1']*100:<9.1f}% {r['Recall@10']*100:<10.1f}% "
            f"{r['MRR']:<8.4f} {r['score']:<8.4f}"
        )
    print("==============================================================")

    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Full grid search results saved to: {out_p}")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Grid search BM25 hyperparameters k1 and b on tasks/dev.json"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/marimo.toml"),
        help="Repository config TOML file",
    )
    parser.add_argument(
        "--tasks",
        type=Path,
        default=DEV_SPLIT_PATH,
        help="Path to tasks file (defaults to tasks/dev.json)",
    )
    parser.add_argument(
        "--k1",
        nargs="+",
        type=float,
        default=DEFAULT_K1_VALUES,
        help="Candidate k1 values",
    )
    parser.add_argument(
        "--b",
        nargs="+",
        type=float,
        default=DEFAULT_B_VALUES,
        help="Candidate b values",
    )
    parser.add_argument("--limit", type=int, default=None, help="Limit number of tasks")
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Path to save grid search JSON results",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    run_grid_search(
        tasks_path=args.tasks,
        k1_values=args.k1,
        b_values=args.b,
        limit=args.limit,
        config=config,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
