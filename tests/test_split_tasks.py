"""Unit tests for dataset/split_tasks.py."""

import json
from pathlib import Path

import pytest

from dataset.split_tasks import (
    load_and_filter_tasks,
    main,
    parse_args,
    save_splits,
    split_tasks,
)


@pytest.fixture
def sample_candidates_and_verified(tmp_path: Path) -> tuple[Path, Path]:
    candidates = [
        {"pr": 1, "issue": 10, "pr_title": "PR 1"},
        {"pr": 2, "issue": 20, "pr_title": "PR 2"},
        {"pr": 3, "issue": 30, "pr_title": "PR 3"},
        {"pr": 4, "issue": 40, "pr_title": "PR 4"},
    ]
    verified = [
        {"pr": 1, "verdict": "ok", "fail_to_pass": ["test_1"], "groups": ["test"]},
        {"pr": 2, "verdict": "fail", "fail_to_pass": []},
        {"pr": 3, "verdict": "partial", "fail_to_pass": ["test_3"]},
    ]
    cand_path = tmp_path / "candidates.json"
    ver_path = tmp_path / "verified.json"
    cand_path.write_text(json.dumps(candidates), encoding="utf-8")
    ver_path.write_text(json.dumps(verified), encoding="utf-8")
    return cand_path, ver_path


def test_load_and_filter_tasks_success(sample_candidates_and_verified: tuple[Path, Path]) -> None:
    cand_path, ver_path = sample_candidates_and_verified
    tasks = load_and_filter_tasks(cand_path, ver_path)
    # PR 1 is ok, PR 3 is partial; PR 2 is fail (excluded); PR 4 is unverified (excluded)
    assert len(tasks) == 2
    prs = {t["pr"] for t in tasks}
    assert prs == {1, 3}
    t1 = next(t for t in tasks if t["pr"] == 1)
    assert t1["verdict"] == "ok"
    assert t1["fail_to_pass"] == ["test_1"]
    assert t1["groups"] == ["test"]


def test_load_and_filter_tasks_missing_files(tmp_path: Path) -> None:
    nonexistent = tmp_path / "missing.json"
    existing = tmp_path / "exists.json"
    existing.write_text("[]", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="Candidates file not found"):
        load_and_filter_tasks(nonexistent, existing)

    with pytest.raises(FileNotFoundError, match="Verified tasks file not found"):
        load_and_filter_tasks(existing, nonexistent)


def test_split_tasks_partitioning() -> None:
    records = [{"pr": i} for i in range(10)]
    dev, test = split_tasks(records, dev_ratio=0.3, seed=42)
    assert len(dev) == 3
    assert len(test) == 7
    # Deterministic
    dev2, test2 = split_tasks(records, dev_ratio=0.3, seed=42)
    assert dev == dev2
    assert test == test2
    # Disjoint
    assert {r["pr"] for r in dev}.isdisjoint({r["pr"] for r in test})


def test_split_tasks_invalid_ratio() -> None:
    records = [{"pr": 1}]
    with pytest.raises(ValueError, match="dev_ratio must be between 0.0 and 1.0"):
        split_tasks(records, dev_ratio=-0.1)
    with pytest.raises(ValueError, match="dev_ratio must be between 0.0 and 1.0"):
        split_tasks(records, dev_ratio=1.5)


def test_save_splits_safeguard_overwrite(tmp_path: Path) -> None:
    dev = [{"pr": 1}]
    test = [{"pr": 2}]
    out_dir = tmp_path / "tasks_out"

    # First write succeeds
    save_splits(dev, test, output_dir=out_dir, overwrite=False)
    assert (out_dir / "dev.json").exists()
    assert (out_dir / "test.json").exists()

    # Second write without overwrite fails
    with pytest.raises(FileExistsError, match="Pass --overwrite"):
        save_splits(dev, test, output_dir=out_dir, overwrite=False)

    # Second write with overwrite succeeds
    new_dev = [{"pr": 10}]
    save_splits(new_dev, test, output_dir=out_dir, overwrite=True)
    saved = json.loads((out_dir / "dev.json").read_text(encoding="utf-8"))
    assert saved[0]["pr"] == 10


def test_parse_args_defaults() -> None:
    args = parse_args([])
    assert args.config == Path("configs/marimo.toml")
    assert args.output_dir == Path("tasks")
    assert args.dev_ratio == 0.3
    assert args.seed == 0
    assert args.overwrite is False


def test_main_cli_execution(sample_candidates_and_verified: tuple[Path, Path], tmp_path: Path) -> None:
    cand_path, ver_path = sample_candidates_and_verified
    out_dir = tmp_path / "out"

    code = main([
        "--candidates", str(cand_path),
        "--verified", str(ver_path),
        "--output-dir", str(out_dir),
        "--dev-ratio", "0.5",
    ])
    assert code == 0
    assert (out_dir / "dev.json").exists()
    assert (out_dir / "test.json").exists()

    # Re-running without overwrite fails with code 1
    code_retry = main([
        "--candidates", str(cand_path),
        "--verified", str(ver_path),
        "--output-dir", str(out_dir),
    ])
    assert code_retry == 1

    # Re-running with --overwrite succeeds
    code_overwrite = main([
        "--candidates", str(cand_path),
        "--verified", str(ver_path),
        "--output-dir", str(out_dir),
        "--overwrite",
    ])
    assert code_overwrite == 0


def test_main_file_not_found(tmp_path: Path) -> None:
    code = main([
        "--candidates", str(tmp_path / "missing.json"),
        "--verified", str(tmp_path / "missing2.json"),
    ])
    assert code == 1


def test_split_tasks_runs_as_script() -> None:
    import subprocess
    import sys

    proc = subprocess.run(
        [sys.executable, "dataset/split_tasks.py", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "Partition verified tasks" in proc.stdout
