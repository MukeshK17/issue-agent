"""Offline unit tests for evals/export_badges.py."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from evals.export_badges import (
    export_badges,
    generate_badge_json,
    main,
    pick_badge_color,
)


def test_pick_badge_color_thresholds() -> None:
    assert pick_badge_color("recall@10", 0.45) == "brightgreen"
    assert pick_badge_color("recall@10", 0.30) == "green"
    assert pick_badge_color("recall@10", 0.18) == "yellowgreen"
    assert pick_badge_color("recall@10", 0.08) == "yellow"
    assert pick_badge_color("recall@10", 0.02) == "orange"


def test_generate_badge_json_percentage() -> None:
    badge = generate_badge_json("recall@10", 0.454, color="brightgreen")
    assert badge["schemaVersion"] == 1
    assert badge["label"] == "recall@10"
    assert badge["message"] == "45.4%"
    assert badge["color"] == "brightgreen"


def test_generate_badge_json_float() -> None:
    badge = generate_badge_json("mrr", 0.2566, color="green")
    assert badge["schemaVersion"] == 1
    assert badge["label"] == "mrr"
    assert badge["message"] == "0.2566"
    assert badge["color"] == "green"


def test_export_badges_missing_input_raises() -> None:
    with pytest.raises(FileNotFoundError):
        export_badges(Path("nonexistent.json"), Path("out"))


def test_export_badges_writes_all_metrics(tmp_path: Path) -> None:
    artifact_file = tmp_path / "results.json"
    artifact_data = {
        "summary": {
            "Recall@1": 0.075,
            "Recall@5": 0.325,
            "Recall@10": 0.454,
            "MRR": 0.2566,
        }
    }
    artifact_file.write_text(json.dumps(artifact_data), encoding="utf-8")

    out_dir = tmp_path / "badges"
    written = export_badges(artifact_file, out_dir)

    assert len(written) == 4
    assert "recall@1" in written
    assert "recall@5" in written
    assert "recall@10" in written
    assert "mrr" in written

    # Inspect generated files
    r10_file = written["recall@10"]
    assert r10_file.exists()
    r10_data = json.loads(r10_file.read_text(encoding="utf-8"))
    assert r10_data["message"] == "45.4%"
    assert r10_data["color"] == "brightgreen"


def test_main_cli(tmp_path: Path) -> None:
    artifact_file = tmp_path / "artifact.json"
    artifact_file.write_text(json.dumps({"summary": {"Recall@10": 0.5}}), encoding="utf-8")
    out_dir = tmp_path / "badge_out"

    with patch("sys.argv", ["export_badges.py", "-i", str(artifact_file), "-o", str(out_dir)]):
        main()

    assert (out_dir / "badge_recall_10.json").exists()
