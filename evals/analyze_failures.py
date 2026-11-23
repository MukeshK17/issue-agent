"""Failure analysis and error diagnostics tool for retrieval evaluations.

Ingests structured JSON outputs from evals/eval_retrieval.py, categorizes task
retrieval outcomes (complete hits, partial hits, complete misses), computes lexical
path overlap diagnostics, and generates structured reports.

Usage:
    python3 evals/analyze_failures.py --input results/dev_retrieval.json [--output report.md]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Ensure repo root is accessible for imports
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from retrieval.tokenizer import tokenize


def categorize_task(first_hit_rank: int | None) -> str:
    """Categorize a retrieval outcome based on the first gold file rank."""
    if first_hit_rank == 1:
        return "complete_hit"
    if first_hit_rank is not None and 1 < first_hit_rank <= 10:
        return "partial_hit"
    return "complete_miss"


def compute_path_overlap(issue_text: str, file_paths: list[str]) -> tuple[float, list[str]]:
    """Compute token Jaccard similarity between issue text and target file paths."""
    issue_tokens = set(tokenize(issue_text))
    if not issue_tokens:
        return 0.0, []

    path_text = " ".join(file_paths)
    path_tokens = set(tokenize(path_text))
    if not path_tokens:
        return 0.0, []

    intersection = issue_tokens.intersection(path_tokens)
    union = issue_tokens.union(path_tokens)
    score = len(intersection) / len(union) if union else 0.0
    return round(score, 4), sorted(intersection)


def diagnose_failure(
    first_hit_rank: int | None,
    overlap_score: float,
    shared_tokens: list[str],
) -> str:
    """Provide a diagnosis rationale for why a task was partially or completely missed."""
    if first_hit_rank is None or first_hit_rank > 10:
        if overlap_score == 0.0 or not shared_tokens:
            return "Lexical Mismatch: Issue description shares zero tokens with target file path."
        return f"Ranking Degradation: Shared tokens {shared_tokens} present, but score fell below top-10."
    return f"Partial Hit: Located at rank #{first_hit_rank}; rank degraded by higher-scoring distractors."


def analyze_eval_results(
    eval_data: dict[str, Any],
    top_n_misses: int | None = None,
) -> dict[str, Any]:
    """Analyze evaluation results and produce structured diagnostic summaries."""
    if "tasks" not in eval_data or "summary" not in eval_data:
        raise ValueError("Invalid evaluation JSON: missing 'tasks' or 'summary' keys")
    if top_n_misses is not None and top_n_misses < 0:
        raise ValueError("top_n_misses must be non-negative")

    tasks: list[dict[str, Any]] = eval_data["tasks"]
    summary: dict[str, Any] = eval_data["summary"]

    complete_hits: list[dict[str, Any]] = []
    partial_hits: list[dict[str, Any]] = []
    complete_misses: list[dict[str, Any]] = []

    for task in tasks:
        first_hit_rank = task.get("first_hit_rank")
        category = categorize_task(first_hit_rank)
        gt_files = task.get("ground_truth_files", [])
        issue_title = task.get("issue_title", "")
        issue_body = task.get("issue_body", "")
        issue_text = "\n".join(text for text in (issue_title, issue_body) if text)

        overlap_score, shared_tokens = compute_path_overlap(issue_text, gt_files)
        if category == "complete_hit":
            diagnosis = "Complete Hit: Relevant file retrieved at rank #1."
        else:
            diagnosis = diagnose_failure(first_hit_rank, overlap_score, shared_tokens)

        enriched_task = {
            **task,
            "category": category,
            "overlap_score": overlap_score,
            "shared_tokens": shared_tokens,
            "diagnosis": diagnosis,
        }

        if category == "complete_hit":
            complete_hits.append(enriched_task)
        elif category == "partial_hit":
            partial_hits.append(enriched_task)
        else:
            complete_misses.append(enriched_task)

    total_tasks = len(tasks)
    partial_ranks = [t["first_hit_rank"] for t in partial_hits if t.get("first_hit_rank") is not None]
    avg_partial_rank = round(sum(partial_ranks) / len(partial_ranks), 2) if partial_ranks else 0.0

    stats = {
        "total_tasks": total_tasks,
        "complete_hits": {
            "count": len(complete_hits),
            "percentage": round((len(complete_hits) / max(total_tasks, 1)) * 100, 1),
        },
        "partial_hits": {
            "count": len(partial_hits),
            "percentage": round((len(partial_hits) / max(total_tasks, 1)) * 100, 1),
            "mean_rank": avg_partial_rank,
        },
        "complete_misses": {
            "count": len(complete_misses),
            "percentage": round((len(complete_misses) / max(total_tasks, 1)) * 100, 1),
        },
    }

    # Slice misses if requested
    reported_misses = complete_misses
    if top_n_misses is not None:
        reported_misses = complete_misses[:top_n_misses]

    return {
        "original_summary": summary,
        "category_stats": stats,
        "complete_hits": complete_hits,
        "partial_hits": partial_hits,
        "complete_misses": reported_misses,
    }


def format_cli_summary(analysis: dict[str, Any]) -> str:
    """Format analysis into a human-readable CLI summary."""
    orig = analysis["original_summary"]
    stats = analysis["category_stats"]

    lines = [
        "============================================================",
        "            RETRIEVAL FAILURE & DIAGNOSTICS REPORT          ",
        "============================================================",
        f"Tasks Evaluated : {stats['total_tasks']}",
        f"Strategy        : {orig.get('strategy', 'unknown')}",
        f"Overall Recall@1: {orig.get('Recall@1', orig.get('recall@1', 0.0)) * 100:.1f}%",
        f"Overall Recall@10: {orig.get('Recall@10', orig.get('recall@10', 0.0)) * 100:.1f}%",
        f"Overall MRR     : {orig.get('MRR', orig.get('mrr', 0.0)):.4f}",
        "------------------------------------------------------------",
        "Outcome Breakdown:",
        f"  • Complete Hits (Rank #1)  : {stats['complete_hits']['count']:>2} ({stats['complete_hits']['percentage']}%)",
        f"  • Partial Hits (Rank #2-10): {stats['partial_hits']['count']:>2} ({stats['partial_hits']['percentage']}%) [avg rank #{stats['partial_hits']['mean_rank']}]",
        f"  • Complete Misses (Rank >10): {stats['complete_misses']['count']:>2} ({stats['complete_misses']['percentage']}%)",
        "============================================================",
    ]

    misses = analysis["complete_misses"]
    if misses:
        lines.append("\nDetailed Miss Diagnostics:")
        for idx, miss in enumerate(misses, 1):
            lines.extend(
                [
                    f"  [{idx}] PR {miss['pr']}: {miss['issue_title'][:65]}",
                    f"      Gold Files    : {', '.join(miss['ground_truth_files'])}",
                    f"      Top Predicted : {', '.join(miss['top_k_retrieved_files'][:3])}",
                    f"      Diagnosis     : {miss['diagnosis']}",
                ]
            )
        lines.append("============================================================")

    return "\n".join(lines)


def format_markdown_report(analysis: dict[str, Any]) -> str:
    """Format analysis into a GitHub-flavored Markdown report."""
    orig = analysis["original_summary"]
    stats = analysis["category_stats"]

    md = [
        "# Retrieval Failure & Diagnostics Report",
        "",
        "## Summary Metrics",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| **Tasks Evaluated** | {stats['total_tasks']} |",
        f"| **Retrieval Strategy** | `{orig.get('strategy', 'unknown')}` |",
        f"| **Complete Hits (Rank #1)** | {stats['complete_hits']['count']} ({stats['complete_hits']['percentage']}%) |",
        f"| **Partial Hits (Rank #2-10)** | {stats['partial_hits']['count']} ({stats['partial_hits']['percentage']}%, avg rank #{stats['partial_hits']['mean_rank']}) |",
        f"| **Complete Misses (Rank >10)** | {stats['complete_misses']['count']} ({stats['complete_misses']['percentage']}%) |",
        f"| **Overall Recall@10** | {orig.get('Recall@10', orig.get('recall@10', 0.0)) * 100:.1f}% |",
        f"| **Overall MRR** | {orig.get('MRR', orig.get('mrr', 0.0)):.4f} |",
        "",
        "## Diagnostic Breakdown of Misses",
        "",
        "| PR | Issue Title | Ground Truth | Top-3 Predicted | Diagnosis |",
        "|:---:|---|---|---|---|",
    ]

    for miss in analysis["complete_misses"]:
        gt = "<br/>".join(f"`{f}`" for f in miss["ground_truth_files"])
        pred = "<br/>".join(f"`{f}`" for f in miss["top_k_retrieved_files"][:3])
        title = miss["issue_title"].replace("|", "/")
        md.append(f"| #{miss['pr']} | {title} | {gt} | {pred} | {miss['diagnosis']} |")

    return "\n".join(md) + "\n"


def filter_tasks_by_category(
    analysis: dict[str, Any],
    category: str = "all",
) -> list[dict[str, Any]]:
    """Filter evaluated tasks by outcome category.

    Args:
        analysis: Full analysis output dictionary from analyze_eval_results().
        category: Filter key ('all', 'complete_hit', 'partial_hit', 'complete_miss').

    Returns:
        List of matching enriched task dictionaries.
    """
    if category == "complete_hit":
        return list(analysis.get("complete_hits", []))
    if category == "partial_hit":
        return list(analysis.get("partial_hits", []))
    if category == "complete_miss":
        return list(analysis.get("complete_misses", []))
    return (
        list(analysis.get("complete_hits", []))
        + list(analysis.get("partial_hits", []))
        + list(analysis.get("complete_misses", []))
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze retrieval benchmark failure diagnostics")
    parser.add_argument(
        "--input",
        "-i",
        type=Path,
        required=True,
        help="Path to evaluation JSON artifact from eval_retrieval.py",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Optional path to output formatted report",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=None,
        help="Limit number of detailed miss diagnostics to display",
    )
    parser.add_argument(
        "--category",
        choices=["all", "complete_hit", "partial_hit", "complete_miss"],
        default="all",
        help="Filter tasks by outcome category",
    )
    parser.add_argument(
        "--format",
        choices=["markdown", "json"],
        default="markdown",
        help="Output serialization format",
    )
    args = parser.parse_args()
    if args.top_n is not None and args.top_n < 0:
        parser.error("--top-n must be non-negative")

    if not args.input.exists():
        print(f"Error: Input file '{args.input}' not found.", file=sys.stderr)
        sys.exit(1)

    eval_data = json.loads(args.input.read_text(encoding="utf-8"))
    analysis = analyze_eval_results(eval_data, top_n_misses=args.top_n)

    cli_text = format_cli_summary(analysis)
    print(cli_text)

    is_json = args.format == "json" or (args.output is not None and args.output.suffix == ".json")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if is_json:
            if args.category != "all":
                filtered = filter_tasks_by_category(analysis, category=args.category)
                payload = {
                    "category": args.category,
                    "count": len(filtered),
                    "tasks": filtered,
                }
            else:
                payload = analysis
            args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(f"\nSaved JSON diagnostic report to {args.output}")
        else:
            md_text = format_markdown_report(analysis)
            args.output.write_text(md_text, encoding="utf-8")
            print(f"\nSaved Markdown failure report to {args.output}")


if __name__ == "__main__":
    main()
