"""Split verified candidate tasks into reproducible benchmark partitions (dev and test).

Loads candidates and verification results, merges verification verdicts,
and splits deterministically into dev/test splits with safety guards.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dataset.config import load_config


def load_and_filter_tasks(candidates_path: Path, verified_path: Path) -> list[dict[str, Any]]:
    """Load candidates and verified tasks, returning merged records with valid verdicts."""
    if not candidates_path.is_file():
        raise FileNotFoundError(f"Candidates file not found: {candidates_path}")
    if not verified_path.is_file():
        raise FileNotFoundError(f"Verified tasks file not found: {verified_path}")

    verified_data = json.loads(verified_path.read_text(encoding="utf-8"))
    verified_map = {r["pr"]: r for r in verified_data}
    candidates_data = json.loads(candidates_path.read_text(encoding="utf-8"))

    final_tasks: list[dict[str, Any]] = []
    for t in candidates_data:
        pr_id = t.get("pr")
        if pr_id in verified_map:
            v_info = verified_map[pr_id]
            verdict = v_info.get("verdict")
            if verdict in ("ok", "partial"):
                record = {
                    **t,
                    "fail_to_pass": v_info.get("fail_to_pass", []),
                    "groups": v_info.get("groups", ["test"]),
                    "verdict": verdict,
                }
                final_tasks.append(record)
    return final_tasks


def split_tasks(
    records: list[dict[str, Any]],
    dev_ratio: float = 0.3,
    seed: int = 0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically partition tasks into dev and test sets."""
    if not (0.0 <= dev_ratio <= 1.0):
        raise ValueError(f"dev_ratio must be between 0.0 and 1.0, got {dev_ratio}")

    shuffled = list(records)
    random.Random(seed).shuffle(shuffled)
    n_dev = round(dev_ratio * len(shuffled))
    dev = shuffled[:n_dev]
    test = shuffled[n_dev:]
    return dev, test


def save_splits(
    dev: list[dict[str, Any]],
    test: list[dict[str, Any]],
    output_dir: Path = Path("tasks"),
    overwrite: bool = False,
) -> None:
    """Save dev and test splits to JSON files, requiring overwrite flag if targets exist."""
    dev_file = output_dir / "dev.json"
    test_file = output_dir / "test.json"

    if not overwrite and (dev_file.exists() or test_file.exists()):
        raise FileExistsError(
            f"Split destination file(s) already exist in {output_dir}. "
            "Pass --overwrite to explicitly replace existing benchmark splits."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    dev_file.write_text(json.dumps(dev, indent=1), encoding="utf-8")
    test_file.write_text(json.dumps(test, indent=1), encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments for task splitting."""
    parser = argparse.ArgumentParser(description="Partition verified tasks into dev and test benchmark splits.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/marimo.toml"),
        help="Path to repository TOML configuration file (default: configs/marimo.toml)",
    )
    parser.add_argument(
        "--candidates",
        type=Path,
        default=None,
        help="Custom path to tasks_candidates.json (defaults to config.paths.data_dir/tasks_candidates.json)",
    )
    parser.add_argument(
        "--verified",
        type=Path,
        default=None,
        help="Custom path to verified_tasks.json (defaults to config.paths.data_dir/verified_tasks.json)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("tasks"),
        help="Output directory for split JSON files (default: tasks)",
    )
    parser.add_argument(
        "--dev-ratio",
        type=float,
        default=0.3,
        help="Ratio of tasks allocated to the development split (default: 0.3)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for deterministic shuffling (default: 0)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=False,
        help="Explicitly overwrite existing split files in output-dir",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for split_tasks."""
    args = parse_args(argv)
    config = load_config(args.config)
    data_dir = Path(config.paths.data_dir)

    candidates_path = args.candidates or (data_dir / "tasks_candidates.json")
    if args.candidates is None and not candidates_path.is_file():
        repo_candidates = Path("data") / f"{config.repository.repo}_tasks_candidates.json"
        if repo_candidates.is_file():
            candidates_path = repo_candidates

    verified_path = args.verified or (data_dir / "verified_tasks.json")
    if args.verified is None and not verified_path.is_file():
        repo_verified = Path("data") / f"{config.repository.repo}_verified_tasks.json"
        if repo_verified.is_file():
            verified_path = repo_verified

    try:
        tasks = load_and_filter_tasks(candidates_path, verified_path)
    except FileNotFoundError as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1

    dev, test = split_tasks(tasks, dev_ratio=args.dev_ratio, seed=args.seed)

    try:
        save_splits(dev, test, output_dir=args.output_dir, overwrite=args.overwrite)
    except FileExistsError as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1

    print(f"dev: {len(dev)} test: {len(test)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
