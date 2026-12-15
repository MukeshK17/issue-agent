"""Aggregate multi-repo agent evaluation JSONs into a Markdown summary table."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class BenchmarkRow:
    """Aggregated summary row for a single evaluation artifact."""

    name: str
    strategy: str
    total: int
    applied: int
    resolved: int
    transient_errors: int

    @property
    def applied_rate(self) -> float:
        return (self.applied / self.total * 100.0) if self.total > 0 else 0.0

    @property
    def resolve_rate(self) -> float:
        return (self.resolved / self.total * 100.0) if self.total > 0 else 0.0


def summarize_file(path: Path) -> BenchmarkRow:
    """Parse an eval_agent JSON file into a BenchmarkRow."""
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    results = data.get("results", [])
    total = len(results)
    applied = sum(1 for r in results if r.get("applied"))
    resolved = sum(1 for r in results if r.get("resolved"))
    transient = sum(
        1
        for r in results
        if any(
            tok in str(r.get("error") or "").lower()
            for tok in ("timed out", "timeout", "429", "502", "503", "504")
        )
    )
    return BenchmarkRow(
        name=path.stem,
        strategy=str(data.get("strategy", "unknown")),
        total=total,
        applied=applied,
        resolved=resolved,
        transient_errors=transient,
    )


def format_markdown_table(rows: list[BenchmarkRow]) -> str:
    """Render BenchmarkRow items as a Markdown comparison table."""
    lines = [
        "| Run | Strategy | Tasks | Applied | Resolved | API Errors |",
        "|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| `{row.name}` | `{row.strategy}` | {row.total} | "
            f"{row.applied} / {row.total} ({row.applied_rate:.1f}%) | "
            f"**{row.resolved} / {row.total} ({row.resolve_rate:.1f}%)** | "
            f"{row.transient_errors} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for summarizing eval_agent_*.json artifacts."""
    parser = argparse.ArgumentParser(description="Summarize eval_agent JSON results into Markdown.")
    parser.add_argument(
        "files",
        nargs="*",
        help="Optional explicit eval_agent JSON files (defaults to data/eval_agent_*.json)",
    )
    parser.add_argument("--output", "-o", default=None, help="Optional Markdown output path")
    args = parser.parse_args(argv)

    paths = [Path(f) for f in args.files] if args.files else sorted(Path("data").glob("eval_agent_*.json"))
    valid_paths = [p for p in paths if p.is_file()]
    if not valid_paths:
        print("No evaluation JSON files found.", file=sys.stderr)
        return 1

    rows = [summarize_file(p) for p in valid_paths]
    table = format_markdown_table(rows)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(table + "\n", encoding="utf-8")
    else:
        print(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
