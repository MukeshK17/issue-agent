"""Regression checker for retrieval evaluation benchmarks.

Compares current evaluation metrics against a baseline (or default dev split floor),
raising alerts and returning non-zero exit codes when retrieval performance degrades
beyond a specified tolerance.

Usage:
    python3 evals/check_regression.py --current results/dev_retrieval.json [--baseline results/baseline.json]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Default dev baseline metrics (AST chunking on tasks/dev.json)
DEFAULT_BASELINE: dict[str, float] = {
    "Recall@1": 0.075,
    "Recall@5": 0.325,
    "Recall@10": 0.454,
    "MRR": 0.2566,
}

METRIC_KEYS: list[str] = ["Recall@1", "Recall@5", "Recall@10", "MRR"]


def extract_summary(data: dict[str, Any]) -> dict[str, float]:
    """Extract and normalize metric dictionary from evaluation artifact or summary payload."""
    source = data.get("summary", data)
    normalized: dict[str, float] = {}

    for key in METRIC_KEYS:
        lower_key = key.lower()
        if key in source:
            normalized[key] = float(source[key])
        elif lower_key in source:
            normalized[key] = float(source[lower_key])
        else:
            raise ValueError(f"Missing required metric '{key}' in evaluation data")

    return normalized


def check_regression(
    current: dict[str, float],
    baseline: dict[str, float],
    tolerance: float = 0.02,
) -> tuple[bool, list[str]]:
    """Compare current metrics to baseline within tolerance.

    Returns:
        tuple[bool, list[str]]: (passed, list of regression alert messages)
    """
    if tolerance < 0:
        raise ValueError("Tolerance must be non-negative")

    passed = True
    alerts: list[str] = []

    for metric in METRIC_KEYS:
        curr_val = current[metric]
        base_val = baseline[metric]
        diff = curr_val - base_val

        # If metric dropped by more than tolerance
        if diff < -tolerance:
            passed = False
            alerts.append(
                f"{metric}: Dropped from {base_val:.4f} to {curr_val:.4f} "
                f"(delta: {diff:+.4f}, allowed tolerance: -{tolerance:.4f})"
            )

    return passed, alerts


def format_comparison_table(
    current: dict[str, float],
    baseline: dict[str, float],
    tolerance: float = 0.02,
) -> str:
    """Format formatted terminal table comparing current against baseline."""
    lines = [
        "============================================================",
        "             RETRIEVAL REGRESSION AUDIT REPORT              ",
        "============================================================",
        f"Tolerance Floor: -{tolerance * 100:.2f}%",
        "------------------------------------------------------------",
        f"{'Metric':<12} | {'Current':<10} | {'Baseline':<10} | {'Delta':<10} | {'Status'}",
        "-------------+------------+------------+------------+-------",
    ]

    for metric in METRIC_KEYS:
        curr = current[metric]
        base = baseline[metric]
        delta = curr - base
        pct_delta = delta * 100
        if delta < -tolerance:
            status = "FAILED"
        elif delta >= 0:
            status = "IMPROVED" if delta > 0.0001 else "MATCH"
        else:
            status = "ACCEPTABLE"

        lines.append(
            f"{metric:<12} | {curr:<10.4f} | {base:<10.4f} | {pct_delta:>+6.2f}%     | {status}"
        )

    lines.append("============================================================")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit retrieval evaluation metrics against regressions")
    parser.add_argument(
        "--current",
        "-c",
        type=Path,
        required=True,
        help="Path to current evaluation JSON file",
    )
    parser.add_argument(
        "--baseline",
        "-b",
        type=Path,
        default=None,
        help="Optional path to baseline evaluation JSON file (defaults to dev split baseline)",
    )
    parser.add_argument(
        "--tolerance",
        "-t",
        type=float,
        default=0.02,
        help="Maximum acceptable metric regression threshold (default: 0.02)",
    )
    args = parser.parse_args()

    if not args.current.exists():
        print(f"Error: Current evaluation file '{args.current}' not found.", file=sys.stderr)
        sys.exit(1)

    curr_data = json.loads(args.current.read_text(encoding="utf-8"))
    curr_summary = extract_summary(curr_data)

    if args.baseline is not None:
        if not args.baseline.exists():
            print(f"Error: Baseline evaluation file '{args.baseline}' not found.", file=sys.stderr)
            sys.exit(1)
        base_data = json.loads(args.baseline.read_text(encoding="utf-8"))
        base_summary = extract_summary(base_data)
    else:
        base_summary = DEFAULT_BASELINE

    passed, alerts = check_regression(curr_summary, base_summary, tolerance=args.tolerance)
    print(format_comparison_table(curr_summary, base_summary, tolerance=args.tolerance))

    if not passed:
        print("\n[REGRESSION ALERT] The following metrics degraded beyond acceptable tolerance:")
        for alert in alerts:
            print(f"  • {alert}")
        sys.exit(1)

    print("\n[AUDIT PASSED] No regressions detected beyond acceptable tolerance.")
    sys.exit(0)


if __name__ == "__main__":
    main()
