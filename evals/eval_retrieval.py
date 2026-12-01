"""Benchmark evaluation harness for retrieval models on dev split.

Measures Recall@1, Recall@5, Recall@10, and MRR over tasks/dev.json.
Respects held-out test split isolation: never touches tasks/test.json.

Run from repository root:  python3 evals/eval_retrieval.py [--limit 5] [--strategy ast|fixed|file] [--config configs/marimo.toml]
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

# Ensure repo root is accessible for imports when invoked directly as a script
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dataset.config import RepoConfig, load_config
from evals.metrics import hit_at_k, recall_at_k, reciprocal_rank
from retrieval.bm25 import BM25Index
from retrieval.chunking import CodeChunk, chunk_file
from retrieval.hybrid import reciprocal_rank_fusion
from retrieval.query_expansion import expand_query
from retrieval.snapshot import get_repo_snapshot
from retrieval.treesitter_chunker import detect_language

DEV_SPLIT_PATH = Path("tasks/dev.json")
MARIMO_REPO_PATH = Path("data/marimo")


def chunk_whole_file(path: str, content: str) -> list[CodeChunk]:
    """Treat entire file as a single retrieval unit."""
    lines = content.splitlines(keepends=True)
    return [
        CodeChunk(
            chunk_id=f"{path}#L1-L{max(1, len(lines))}",
            path=path,
            start_line=1,
            end_line=max(1, len(lines)),
            content=content,
            kind="file",
        )
    ]


def evaluate_retrieval(
    tasks_path: Path = DEV_SPLIT_PATH,
    repo_path: Path | None = None,
    strategy: str = "ast",
    limit: int | None = None,
    config: RepoConfig | None = None,
    output_path: Path | str | None = None,
    query_expansion: bool = False,
) -> dict[str, Any]:
    """Run retrieval benchmark evaluation against tasks in tasks_path."""
    start_time = time.perf_counter()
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

    if not tasks_path.exists():
        print(f"Error: {tasks_path} not found.", file=sys.stderr)
        sys.exit(1)
    if not (repo_path / ".git").exists():
        print(f"Error: Git repository not found at {repo_path}.", file=sys.stderr)
        sys.exit(1)

    tasks = json.loads(tasks_path.read_text(encoding="utf-8"))
    if limit is not None:
        tasks = tasks[:limit]

    recall_1_list: list[float] = []
    recall_5_list: list[float] = []
    recall_10_list: list[float] = []
    hit_1_list: list[float] = []
    hit_5_list: list[float] = []
    hit_10_list: list[float] = []
    mrr_list: list[float] = []
    task_results: list[dict[str, Any]] = []

    print(f"Evaluating BM25 retrieval on {len(tasks)} tasks (chunking strategy: {strategy})...")
    print(f"Repository source prefix: {config.paths.source_prefix}")

    for idx, task in enumerate(tasks, 1):
        pr = task["pr"]
        task_id = task.get("task_id", f"pr-{pr}")
        base_sha = task["base_sha"]
        gt_files = task.get("source_files", [])
        if not gt_files:
            continue

        # Snapshot codebase at base commit using dynamic source filter
        if strategy == "treesitter":
            def _multilang_filter(path: str) -> bool:
                return (
                    path.startswith(config.paths.source_prefix)
                    and detect_language(path) is not None
                )

            path_filter = _multilang_filter
        else:
            path_filter = config.is_python_source

        snapshot = get_repo_snapshot(
            repo_path=repo_path,
            commit_sha=base_sha,
            path_filter=path_filter,
        )

        # Build query
        if query_expansion:
            query = expand_query(task.get("issue_title", ""), task.get("issue_body", ""))
        else:
            query = f"{task.get('issue_title', '')}\n{task.get('issue_body', '')}"

        # Chunk files and retrieve
        ranked_files: list[str]
        if strategy == "hybrid":
            ast_chunks: list[CodeChunk] = []
            file_chunks: list[CodeChunk] = []
            for file_path, content in snapshot.items():
                ast_chunks.extend(chunk_file(file_path, content, strategy="ast"))
                file_chunks.extend(chunk_whole_file(file_path, content))
            index_ast = BM25Index(ast_chunks)
            index_file = BM25Index(file_chunks)
            ast_ranking = index_ast.rank_files(query, top_k=20)
            file_ranking = index_file.rank_files(query, top_k=20)
            fused = reciprocal_rank_fusion([ast_ranking, file_ranking])
            ranked_files = [f for f, _ in fused[:20]]
        else:
            all_chunks: list[CodeChunk] = []
            for file_path, content in snapshot.items():
                if strategy == "file":
                    all_chunks.extend(chunk_whole_file(file_path, content))
                else:
                    all_chunks.extend(chunk_file(file_path, content, strategy=strategy))
            index = BM25Index(all_chunks)
            ranked_files = [f for f, _ in index.rank_files(query, top_k=20)]

        r1 = recall_at_k(ranked_files, gt_files, 1)
        r5 = recall_at_k(ranked_files, gt_files, 5)
        r10 = recall_at_k(ranked_files, gt_files, 10)
        h1 = hit_at_k(ranked_files, gt_files, 1)
        h5 = hit_at_k(ranked_files, gt_files, 5)
        h10 = hit_at_k(ranked_files, gt_files, 10)
        mrr = reciprocal_rank(ranked_files, gt_files)

        recall_1_list.append(r1)
        recall_5_list.append(r5)
        recall_10_list.append(r10)
        hit_1_list.append(h1)
        hit_5_list.append(h5)
        hit_10_list.append(h10)
        mrr_list.append(mrr)

        first_hit_rank: int | None = None
        for r_idx, f in enumerate(ranked_files, start=1):
            if f in gt_files:
                first_hit_rank = r_idx
                break

        task_results.append(
            {
                "task_id": task_id,
                "pr": pr,
                "issue_title": task.get("issue_title", ""),
                "issue_body": task.get("issue_body", ""),
                "ground_truth_files": gt_files,
                "top_k_retrieved_files": ranked_files[:10],
                "first_hit_rank": first_hit_rank,
                "hit@1": h1,
                "hit@5": h5,
                "hit@10": h10,
                "recall@1": r1,
                "recall@5": r5,
                "recall@10": r10,
                "mrr": mrr,
            }
        )

        print(
            f"  [{idx}/{len(tasks)}] PR {pr:<5} | Hit@1: {h1:.0f} | Hit@5: {h5:.0f} | Hit@10: {h10:.0f} | MRR: {mrr:.3f}"
        )

    duration = round(time.perf_counter() - start_time, 2)
    n = max(len(recall_1_list), 1)
    metrics: dict[str, Any] = {
        "Recall@1": sum(recall_1_list) / n,
        "Recall@5": sum(recall_5_list) / n,
        "Recall@10": sum(recall_10_list) / n,
        "HitRate@1": sum(hit_1_list) / n,
        "HitRate@5": sum(hit_5_list) / n,
        "HitRate@10": sum(hit_10_list) / n,
        "MRR": sum(mrr_list) / n,
        "tasks_evaluated": len(recall_1_list),
        "strategy": strategy,
        "duration_seconds": duration,
    }

    print("\n==============================================")
    print("      RETRIEVAL BENCHMARK RESULTS (DEV)       ")
    print("==============================================")
    print(f"Tasks Evaluated : {metrics['tasks_evaluated']}")
    print(f"Chunking Mode   : {strategy}")
    if output_path is not None:
        print(f"Duration        : {duration:.2f}s")
    print(f"HitRate@1       : {metrics['HitRate@1'] * 100:.1f}%")
    print(f"HitRate@5       : {metrics['HitRate@5'] * 100:.1f}%")
    print(f"HitRate@10      : {metrics['HitRate@10'] * 100:.1f}%")
    print(f"Recall@1        : {metrics['Recall@1'] * 100:.1f}%")
    print(f"Recall@5        : {metrics['Recall@5'] * 100:.1f}%")
    print(f"Recall@10       : {metrics['Recall@10'] * 100:.1f}%")
    print(f"MRR             : {metrics['MRR']:.4f}")
    print("==============================================")

    if output_path is not None:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        summary = {
            **metrics,
            "recall@1": metrics["Recall@1"],
            "recall@5": metrics["Recall@5"],
            "recall@10": metrics["Recall@10"],
            "mrr": metrics["MRR"],
        }
        artifact = {
            "summary": summary,
            "tasks": task_results,
        }
        out_file.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
        print(f"Saved structured evaluation results to {out_file}")

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate code retrieval on tasks/dev.json")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/marimo.toml"),
        help="Path to repository configuration TOML file",
    )
    parser.add_argument(
        "--strategy",
        choices=["ast", "treesitter", "fixed", "file", "hybrid"],
        default="ast",
    )
    parser.add_argument("--limit", type=int, default=None, help="Limit number of tasks to evaluate")
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Path to write structured JSON evaluation results",
    )
    parser.add_argument(
        "--query-expansion",
        action="store_true",
        help="Enable traceback and error signature query expansion",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    evaluate_retrieval(
        strategy=args.strategy,
        limit=args.limit,
        config=config,
        output_path=args.output,
        query_expansion=args.query_expansion,
    )


if __name__ == "__main__":
    main()
