"""Unified retrieval benchmark comparison runner.

Executes file, ast, and hybrid retrieval strategies against tasks/dev.json,
aggregates evaluation metrics, and renders a comparative Markdown table.
Strictly prohibits evaluation against held-out test splits (tasks/test.json).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

# Ensure repo root is in sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dataset.config import RepoConfig, load_config
from evals.eval_retrieval import evaluate_retrieval

DEV_SPLIT_PATH = Path("tasks/dev.json")
DEFAULT_STRATEGIES = ["file", "ast", "hybrid"]


def validate_tasks_path(tasks_path: Path | str) -> Path:
    """Validate that tasks_path is not targeting the held-out test split.

    Args:
        tasks_path: Path to benchmark tasks JSON file.

    Returns:
        Validated Path object.

    Raises:
        ValueError: If tasks_path references 'test.json' or held-out test split.
    """
    path_obj = Path(tasks_path)
    if "test.json" in path_obj.name:
        raise ValueError(
            "Evaluating on held-out test split (test.json) is strictly prohibited "
            "to prevent benchmark contamination."
        )
    return path_obj


def format_comparison_markdown(results: list[dict[str, Any]]) -> str:
    """Format benchmark evaluation results into an aligned Markdown table.

    Args:
        results: List of evaluation metric dictionaries, each including 'strategy'.

    Returns:
        Formatted Markdown table string.
    """
    headers = [
        "Strategy",
        "Tasks",
        "HitRate@1",
        "HitRate@5",
        "HitRate@10",
        "Recall@1",
        "Recall@5",
        "Recall@10",
        "MRR",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for r in results:
        strat = str(r.get("strategy", "unknown"))
        tasks = str(r.get("tasks_evaluated", 0))
        h1 = f"{r.get('HitRate@1', 0.0) * 100:.1f}%"
        h5 = f"{r.get('HitRate@5', 0.0) * 100:.1f}%"
        h10 = f"{r.get('HitRate@10', 0.0) * 100:.1f}%"
        r1 = f"{r.get('Recall@1', 0.0) * 100:.1f}%"
        r5 = f"{r.get('Recall@5', 0.0) * 100:.1f}%"
        r10 = f"{r.get('Recall@10', 0.0) * 100:.1f}%"
        mrr = f"{r.get('MRR', 0.0):.4f}"

        row = [strat, tasks, h1, h5, h10, r1, r5, r10, mrr]
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines)


def run_benchmarks(
    tasks_path: Path | str = DEV_SPLIT_PATH,
    repo_path: Path | None = None,
    strategies: list[str] | None = None,
    limit: int | None = None,
    config: RepoConfig | None = None,
    output_path: Path | str | None = None,
    query_expansion: bool = False,
) -> list[dict[str, Any]]:
    """Run sequential retrieval benchmarks across multiple strategies.

    Args:
        tasks_path: Path to tasks json (default tasks/dev.json).
        repo_path: Optional repository root path.
        strategies: List of chunking/retrieval strategies to evaluate.
        limit: Optional maximum number of tasks to run per strategy.
        config: Optional RepoConfig instance.
        output_path: Optional path to write output Markdown comparison report.
        query_expansion: Whether to activate traceback query expansion.

    Returns:
        List of result metric dictionaries.
    """
    valid_tasks_path = validate_tasks_path(tasks_path)
    if strategies is None:
        strategies = list(DEFAULT_STRATEGIES)

    results: list[dict[str, Any]] = []

    print("==================================================")
    print("STARTING RETRIEVAL BENCHMARK COMPARISON SUITE")
    print(f"Tasks: {valid_tasks_path}")
    print(f"Strategies: {', '.join(strategies)}")
    print("==================================================")

    for strategy in strategies:
        print(f"\n---> Evaluating strategy: {strategy}")
        metrics = evaluate_retrieval(
            tasks_path=valid_tasks_path,
            repo_path=repo_path,
            strategy=strategy,
            limit=limit,
            config=config,
            query_expansion=query_expansion,
        )
        record = {
            "strategy": strategy,
            **metrics,
        }
        results.append(record)

    markdown_table = format_comparison_markdown(results)
    print("\n\n" + markdown_table + "\n")

    if output_path is not None:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(markdown_table + "\n", encoding="utf-8")
        print(f"Comparison report written to: {out_file}")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unified retrieval benchmark comparison runner over tasks/dev.json"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/marimo.toml"),
        help="Path to repository configuration TOML file",
    )
    parser.add_argument(
        "--tasks",
        type=Path,
        default=DEV_SPLIT_PATH,
        help="Path to task dataset (defaults to tasks/dev.json)",
    )
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=DEFAULT_STRATEGIES,
        help="List of strategies to evaluate (e.g. file ast hybrid)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of tasks to evaluate per strategy",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Optional path to save Markdown comparison report (e.g. results/dev_retrieval_comparison.md)",
    )
    parser.add_argument(
        "--query-expansion",
        action="store_true",
        help="Enable traceback and error signature query expansion",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    run_benchmarks(
        tasks_path=args.tasks,
        strategies=args.strategies,
        limit=args.limit,
        config=config,
        output_path=args.output,
        query_expansion=args.query_expansion,
    )


if __name__ == "__main__":
    main()
