"""Export retrieval evaluation metrics into Shields.io compatible JSON badge endpoints."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Ensure repo root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def pick_badge_color(metric_name: str, value: float) -> str:
    """Determine badge color based on metric threshold value.

    Args:
        metric_name: Identifier for the metric (e.g. recall@10, mrr).
        value: Numeric value between 0.0 and 1.0.

    Returns:
        Shields.io color name string.
    """
    if value >= 0.40:
        return "brightgreen"
    if value >= 0.25:
        return "green"
    if value >= 0.15:
        return "yellowgreen"
    if value >= 0.05:
        return "yellow"
    return "orange"


def generate_badge_json(
    label: str,
    value: str | float,
    color: str = "blue",
) -> dict[str, Any]:
    """Generate Shields.io endpoint schema compliant JSON dictionary.

    Args:
        label: Badge label shown on the left.
        value: Metric value formatted string or raw float.
        color: Badge right-side background color.

    Returns:
        Shields.io endpoint schema dictionary.
    """
    if isinstance(value, float):
        # Format percentages for recall metrics, float for MRR
        if "recall" in label.lower() or "hit" in label.lower():
            message = f"{value * 100:.1f}%"
        else:
            message = f"{value:.4f}"
    else:
        message = str(value)

    return {
        "schemaVersion": 1,
        "label": label,
        "message": message,
        "color": color,
    }


def export_badges(
    input_artifact_path: Path | str,
    output_dir: Path | str,
) -> dict[str, Path]:
    """Parse evaluation artifact and export badge JSON files for key metrics.

    Args:
        input_artifact_path: Path to evaluation JSON artifact.
        output_dir: Destination directory for badge JSON endpoints.

    Returns:
        Mapping of metric key to generated badge JSON Path.
    """
    in_path = Path(input_artifact_path)
    if not in_path.is_file():
        raise FileNotFoundError(f"Evaluation artifact not found: {in_path}")

    data = json.loads(in_path.read_text(encoding="utf-8"))
    summary = data.get("summary", data)

    out_directory = Path(output_dir)
    out_directory.mkdir(parents=True, exist_ok=True)

    metrics_to_export = [
        ("recall@1", "Recall@1"),
        ("recall@5", "Recall@5"),
        ("recall@10", "Recall@10"),
        ("mrr", "MRR"),
    ]

    written_paths: dict[str, Path] = {}

    for slug, display_name in metrics_to_export:
        val: Any = None
        for key in (display_name, display_name.lower(), slug, slug.upper()):
            if key in summary:
                val = summary[key]
                break

        if val is None:
            continue

        try:
            num_val = float(val)
        except (ValueError, TypeError):
            continue

        color = pick_badge_color(slug, num_val)
        badge_data = generate_badge_json(label=slug, value=num_val, color=color)

        badge_file = out_directory / f"badge_{slug.replace('@', '_')}.json"
        badge_file.write_text(json.dumps(badge_data, indent=2), encoding="utf-8")
        written_paths[slug] = badge_file

    return written_paths


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export Shields.io JSON badge endpoints from retrieval evaluation artifact"
    )
    parser.add_argument(
        "--input",
        "-i",
        type=Path,
        required=True,
        help="Path to evaluation results JSON artifact",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=Path,
        default=Path("results/badges"),
        help="Directory to save generated badge JSON endpoints",
    )
    args = parser.parse_args()

    written = export_badges(args.input, args.output_dir)
    print(f"Generated {len(written)} Shields.io badges in {args.output_dir}:")
    for metric, path in written.items():
        print(f"  - {metric}: {path}")


if __name__ == "__main__":
    main()
