"""Generate comprehensive Markdown evaluation reports from benchmark run results.

Parses evaluation metrics across multiple strategies, computes performance deltas against
baselines, flags regressions, and renders formatted comparative Markdown tables.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

METRIC_FORMATTERS: dict[str, tuple[str, bool]] = {
    "HitRate@1": ("HitRate@1", True),
    "HitRate@5": ("HitRate@5", True),
    "HitRate@10": ("HitRate@10", True),
    "Recall@1": ("Recall@1", True),
    "Recall@5": ("Recall@5", True),
    "Recall@10": ("Recall@10", True),
    "MRR": ("MRR", False),
    "RBP": ("RBP", False),
}


def load_benchmark_results(path: Path | str) -> list[dict[str, Any]]:
    """Load benchmark evaluation results from a JSON file."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Benchmark results file not found: {path}")

    data = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data
    elif isinstance(data, dict):
        if "results" in data and isinstance(data["results"], list):
            return data["results"]
        return [data]
    else:
        raise TypeError(f"Unexpected JSON structure in {path}: expected list or dict")


def calculate_deltas(
    results: list[dict[str, Any]],
    baseline_strategy: str | None = None,
) -> dict[str, dict[str, float]]:
    """Compute metric differences (strategy - baseline) for all strategies."""
    if not results:
        return {}

    # Pick baseline record
    baseline_record: dict[str, Any] | None = None
    if baseline_strategy:
        for r in results:
            if str(r.get("strategy")) == baseline_strategy:
                baseline_record = r
                break
    if baseline_record is None:
        baseline_record = results[0]

    deltas: dict[str, dict[str, float]] = {}
    for r in results:
        strat = str(r.get("strategy", "unknown"))
        deltas[strat] = {}
        for metric in METRIC_FORMATTERS:
            val = float(r.get(metric, 0.0))
            base_val = float(baseline_record.get(metric, 0.0))
            deltas[strat][metric] = val - base_val

    return deltas


def _format_metric_val(val: float, is_percentage: bool) -> str:
    if is_percentage:
        return f"{val * 100:.1f}%"
    return f"{val:.4f}"


def _format_delta(delta: float, is_percentage: bool) -> str:
    if abs(delta) < 1e-5:
        return "0.0%" if is_percentage else "0.0000"
    sign = "+" if delta > 0 else ""
    if is_percentage:
        return f"{sign}{delta * 100:.1f}%"
    return f"{sign}{delta:.4f}"


def render_markdown_report(
    results: list[dict[str, Any]],
    baseline_strategy: str | None = None,
    title: str = "Retrieval Benchmark Evaluation Report",
) -> str:
    """Render benchmark results into a formatted Markdown report with deltas and highlights."""
    if not results:
        return f"# {title}\n\n*No evaluation results provided.*"

    resolved_baseline = baseline_strategy or str(results[0].get("strategy", ""))
    deltas = calculate_deltas(results, resolved_baseline)

    # Find highest value per metric for highlighting
    best_vals: dict[str, float] = {}
    for metric in METRIC_FORMATTERS:
        best_vals[metric] = max(float(r.get(metric, 0.0)) for r in results)

    # Build comparative table
    headers = ["Strategy", "Tasks"] + [name for name, _ in METRIC_FORMATTERS.values()]
    lines = [
        f"# {title}",
        "",
        f"**Baseline Strategy:** `{resolved_baseline}`",
        "",
        "### Performance Metrics",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for r in results:
        strat = str(r.get("strategy", "unknown"))
        tasks = str(r.get("tasks_evaluated", len(r.get("per_task_results", []))))
        row = [f"`{strat}`", tasks]

        for metric_key, (_, is_pct) in METRIC_FORMATTERS.items():
            val = float(r.get(metric_key, 0.0))
            fmt_val = _format_metric_val(val, is_pct)
            if val == best_vals[metric_key] and len(results) > 1 and val > 0.0:
                fmt_val = f"**{fmt_val}** 🏆"

            delta = deltas.get(strat, {}).get(metric_key, 0.0)
            if strat != resolved_baseline:
                d_str = _format_delta(delta, is_pct)
                fmt_val = f"{fmt_val} ({d_str})"

            row.append(fmt_val)

        lines.append("| " + " | ".join(row) + " |")

    # Add Summary Observations
    lines.extend([
        "",
        "### Key Observations",
        "",
    ])

    regressions = []
    improvements = []
    for strat, strat_deltas in deltas.items():
        if strat == resolved_baseline:
            continue
        h10_delta = strat_deltas.get("HitRate@10", 0.0)
        mrr_delta = strat_deltas.get("MRR", 0.0)
        if h10_delta < -0.01 or mrr_delta < -0.01:
            regressions.append(
                f"- ⚠️ **Regression in `{strat}`**: HitRate@10 {_format_delta(h10_delta, True)}, MRR {_format_delta(mrr_delta, False)}"
            )
        elif h10_delta > 0.01 or mrr_delta > 0.01:
            improvements.append(
                f"- 🚀 **Improvement in `{strat}`**: HitRate@10 {_format_delta(h10_delta, True)}, MRR {_format_delta(mrr_delta, False)}"
            )

    if improvements:
        lines.extend(improvements)
    if regressions:
        lines.extend(regressions)
    if not improvements and not regressions:
        lines.append("- Performance across evaluated strategies remains closely aligned with baseline.")

    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for benchmark report generator."""
    parser = argparse.ArgumentParser(description="Generate Markdown comparison report from benchmark results.")
    parser.add_argument("results_file", type=Path, help="Path to input benchmark results JSON file")
    parser.add_argument("--output", type=Path, default=None, help="Optional output path for Markdown report")
    parser.add_argument("--baseline", type=str, default=None, help="Designated baseline strategy for delta comparison")
    parser.add_argument("--title", type=str, default="Retrieval Benchmark Evaluation Report", help="Report title")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for generate_report."""
    args = parse_args(argv)
    try:
        results = load_benchmark_results(args.results_file)
    except (FileNotFoundError, ValueError, TypeError) as err:
        print(f"Error loading results: {err}", file=sys.stderr)
        return 1

    report_md = render_markdown_report(results, baseline_strategy=args.baseline, title=args.title)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report_md, encoding="utf-8")
        print(f"Report written to {args.output}")
    else:
        print(report_md)

    return 0


if __name__ == "__main__":
    sys.exit(main())
