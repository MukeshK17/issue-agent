"""Offline unit tests for evals/analyze_failures.py."""

import json
from pathlib import Path

import pytest

from evals.analyze_failures import (
    analyze_eval_results,
    categorize_task,
    compute_path_overlap,
    diagnose_failure,
    filter_tasks_by_category,
    format_cli_summary,
    format_markdown_report,
    main,
)


def test_categorize_task() -> None:
    assert categorize_task(1) == "complete_hit"
    assert categorize_task(2) == "partial_hit"
    assert categorize_task(5) == "partial_hit"
    assert categorize_task(10) == "partial_hit"
    assert categorize_task(11) == "complete_miss"
    assert categorize_task(None) == "complete_miss"


def test_compute_path_overlap() -> None:
    score, shared = compute_path_overlap("Fix router routing bug", ["src/router.py"])
    assert "router" in shared
    assert score > 0.0

    score_empty, shared_empty = compute_path_overlap("", ["src/router.py"])
    assert score_empty == 0.0
    assert shared_empty == []

    score_no_overlap, shared_none = compute_path_overlap("Fix slider UI", ["backend/database.py"])
    assert score_no_overlap == 0.0
    assert shared_none == []


def test_diagnose_failure() -> None:
    # Partial hit
    diag_part = diagnose_failure(3, 0.2, ["runner"])
    assert "Partial Hit: Located at rank #3" in diag_part

    # Miss with lexical mismatch
    diag_mismatch = diagnose_failure(None, 0.0, [])
    assert "Lexical Mismatch" in diag_mismatch

    # Miss with ranking degradation
    diag_deg = diagnose_failure(15, 0.15, ["slider"])
    assert "Ranking Degradation" in diag_deg
    assert "slider" in diag_deg


def test_analyze_eval_results_invalid_format() -> None:
    with pytest.raises(ValueError, match="Invalid evaluation JSON"):
        analyze_eval_results({})


def test_analyze_eval_results_negative_top_n() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        analyze_eval_results({"summary": {}, "tasks": []}, top_n_misses=-1)


def test_analyze_eval_results_offline() -> None:
    eval_data = {
        "summary": {
            "strategy": "ast",
            "Recall@1": 0.333,
            "Recall@10": 0.667,
            "MRR": 0.45,
        },
        "tasks": [
            {
                "task_id": "task-1",
                "pr": 101,
                "issue_title": "Fix router crash",
                "issue_body": "Router fails during deep path matching",
                "ground_truth_files": ["src/router.py"],
                "top_k_retrieved_files": ["src/router.py", "src/other.py"],
                "first_hit_rank": 1,
            },
            {
                "task_id": "task-2",
                "pr": 102,
                "issue_title": "Update button styles",
                "issue_body": "Button text color and border radius are inconsistent",
                "ground_truth_files": ["src/ui/button.py"],
                "top_k_retrieved_files": ["src/ui/card.py", "src/ui/button.py"],
                "first_hit_rank": 2,
            },
            {
                "task_id": "task-3",
                "pr": 103,
                "issue_title": "Database connection pool timeout",
                "issue_body": "Pool contention causes retry storms under load",
                "ground_truth_files": ["src/db/pool.py"],
                "top_k_retrieved_files": ["src/ui/slider.py"],
                "first_hit_rank": None,
            },
        ],
    }

    analysis = analyze_eval_results(eval_data, top_n_misses=5)

    stats = analysis["category_stats"]
    assert stats["total_tasks"] == 3
    assert stats["complete_hits"]["count"] == 1
    assert stats["complete_hits"]["percentage"] == 33.3
    assert stats["partial_hits"]["count"] == 1
    assert stats["partial_hits"]["mean_rank"] == 2.0
    assert stats["complete_misses"]["count"] == 1

    hit = analysis["complete_hits"][0]
    assert hit["diagnosis"] == "Complete Hit: Relevant file retrieved at rank #1."

    assert len(analysis["complete_misses"]) == 1
    miss = analysis["complete_misses"][0]
    assert miss["pr"] == 103
    assert "Ranking Degradation" in miss["diagnosis"]
    assert "pool" in miss["diagnosis"]


def test_analyze_eval_results_uses_issue_body_for_overlap() -> None:
    eval_data = {
        "summary": {"strategy": "ast"},
        "tasks": [
            {
                "task_id": "task-body",
                "pr": 104,
                "issue_title": "UI polish request",
                "issue_body": "Fix database pool exhaustion in worker scheduler",
                "ground_truth_files": ["src/db/pool.py"],
                "top_k_retrieved_files": ["src/ui/slider.py"],
                "first_hit_rank": None,
            }
        ],
    }

    analysis = analyze_eval_results(eval_data)
    miss = analysis["complete_misses"][0]
    assert "Ranking Degradation" in miss["diagnosis"]
    assert "pool" in miss["shared_tokens"]


def test_format_reports_and_cli_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eval_data = {
        "summary": {
            "strategy": "file",
            "Recall@1": 0.5,
            "Recall@10": 1.0,
            "MRR": 0.75,
        },
        "tasks": [
            {
                "task_id": "task-1",
                "pr": 201,
                "issue_title": "Fix chart render error",
                "issue_body": "Chart parser crashes for invalid legend payloads",
                "ground_truth_files": ["src/chart.py"],
                "top_k_retrieved_files": ["src/chart.py"],
                "first_hit_rank": 1,
            },
            {
                "task_id": "task-2",
                "pr": 202,
                "issue_title": "Fix markdown parse issue",
                "issue_body": "Parser falls back to plain text for nested lists",
                "ground_truth_files": ["src/md.py"],
                "top_k_retrieved_files": ["src/utils.py"],
                "first_hit_rank": None,
            },
        ],
    }

    in_file = tmp_path / "eval_out.json"
    in_file.write_text(json.dumps(eval_data), encoding="utf-8")
    out_md = tmp_path / "report.md"

    analysis = analyze_eval_results(eval_data)
    cli_out = format_cli_summary(analysis)
    assert "RETRIEVAL FAILURE & DIAGNOSTICS REPORT" in cli_out
    assert "Complete Hits (Rank #1)" in cli_out

    md_out = format_markdown_report(analysis)
    assert "# Retrieval Failure & Diagnostics Report" in md_out
    assert "| #201 |" in md_out or "| #202 |" in md_out

    # Test main() CLI execution
    monkeypatch.setattr(
        "sys.argv",
        ["analyze_failures.py", "--input", str(in_file), "--output", str(out_md), "--top-n", "2"],
    )
    main()

    assert out_md.exists()
    assert "Retrieval Failure & Diagnostics Report" in out_md.read_text(encoding="utf-8")


def test_main_cli_missing_input(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    missing = tmp_path / "nonexistent.json"
    monkeypatch.setattr("sys.argv", ["analyze_failures.py", "--input", str(missing)])
    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == 1


def test_main_cli_rejects_negative_top_n(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    in_file = tmp_path / "eval_out.json"
    in_file.write_text(json.dumps({"summary": {}, "tasks": []}), encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["analyze_failures.py", "--input", str(in_file), "--top-n", "-1"])
    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == 2


def test_filter_tasks_by_category() -> None:
    analysis = {
        "complete_hits": [{"pr": 1}],
        "partial_hits": [{"pr": 2}],
        "complete_misses": [{"pr": 3}],
    }

    hits = filter_tasks_by_category(analysis, "complete_hit")
    assert len(hits) == 1 and hits[0]["pr"] == 1

    partial = filter_tasks_by_category(analysis, "partial_hit")
    assert len(partial) == 1 and partial[0]["pr"] == 2

    misses = filter_tasks_by_category(analysis, "complete_miss")
    assert len(misses) == 1 and misses[0]["pr"] == 3

    all_tasks = filter_tasks_by_category(analysis, "all")
    assert len(all_tasks) == 3


def test_main_cli_json_export_filtered(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    in_file = tmp_path / "eval_out.json"
    eval_artifact = {
        "summary": {"tasks_evaluated": 2, "Recall@1": 0.5, "Recall@10": 0.5, "MRR": 0.5},
        "tasks": [
            {
                "pr": 100,
                "first_hit_rank": 1,
                "issue_title": "Fix crash",
                "issue_body": "body",
                "ground_truth_files": ["a.py"],
                "top_k_retrieved_files": ["a.py"],
            },
            {
                "pr": 101,
                "first_hit_rank": None,
                "issue_title": "Add feature",
                "issue_body": "body",
                "ground_truth_files": ["b.py"],
                "top_k_retrieved_files": ["c.py"],
            },
        ],
    }
    in_file.write_text(json.dumps(eval_artifact), encoding="utf-8")
    out_json = tmp_path / "filtered_misses.json"

    monkeypatch.setattr(
        "sys.argv",
        [
            "analyze_failures.py",
            "--input", str(in_file),
            "--output", str(out_json),
            "--category", "complete_miss",
            "--format", "json",
        ],
    )
    main()

    assert out_json.exists()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["category"] == "complete_miss"
    assert data["count"] == 1
    assert data["tasks"][0]["pr"] == 101

