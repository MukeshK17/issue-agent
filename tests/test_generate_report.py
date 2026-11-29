"""Unit tests for evals/generate_report.py."""

import json
from pathlib import Path

import pytest

from evals.generate_report import (
    calculate_deltas,
    load_benchmark_results,
    main,
    render_markdown_report,
)


@pytest.fixture
def sample_results() -> list[dict[str, object]]:
    return [
        {
            "strategy": "file",
            "tasks_evaluated": 20,
            "HitRate@1": 0.20,
            "HitRate@5": 0.40,
            "HitRate@10": 0.50,
            "Recall@1": 0.15,
            "Recall@5": 0.35,
            "Recall@10": 0.45,
            "MRR": 0.3125,
            "RBP": 0.2850,
        },
        {
            "strategy": "hybrid",
            "tasks_evaluated": 20,
            "HitRate@1": 0.30,
            "HitRate@5": 0.55,
            "HitRate@10": 0.65,
            "Recall@1": 0.25,
            "Recall@5": 0.48,
            "Recall@10": 0.58,
            "MRR": 0.4250,
            "RBP": 0.3920,
        },
        {
            "strategy": "regressed_ast",
            "tasks_evaluated": 20,
            "HitRate@1": 0.10,
            "HitRate@5": 0.25,
            "HitRate@10": 0.35,
            "Recall@1": 0.08,
            "Recall@5": 0.20,
            "Recall@10": 0.30,
            "MRR": 0.1800,
            "RBP": 0.1500,
        },
    ]


def test_load_benchmark_results_formats(tmp_path: Path, sample_results: list[dict[str, object]]) -> None:
    # 1. As list
    list_file = tmp_path / "results_list.json"
    list_file.write_text(json.dumps(sample_results), encoding="utf-8")
    loaded_list = load_benchmark_results(list_file)
    assert len(loaded_list) == 3

    # 2. As dict with 'results' key
    dict_file = tmp_path / "results_dict.json"
    dict_file.write_text(json.dumps({"results": sample_results}), encoding="utf-8")
    loaded_dict = load_benchmark_results(dict_file)
    assert len(loaded_dict) == 3

    # 3. Missing file
    with pytest.raises(FileNotFoundError):
        load_benchmark_results(tmp_path / "nonexistent.json")

    # 4. Bad json
    bad_file = tmp_path / "bad.json"
    bad_file.write_text('"string scalar"', encoding="utf-8")
    with pytest.raises(TypeError, match="Unexpected JSON structure"):
        load_benchmark_results(bad_file)


def test_calculate_deltas(sample_results: list[dict[str, object]]) -> None:
    deltas = calculate_deltas(sample_results, baseline_strategy="file")
    assert "hybrid" in deltas
    assert "file" in deltas

    # file against file is 0 delta
    assert deltas["file"]["HitRate@10"] == 0.0

    # hybrid - file delta
    assert pytest.approx(deltas["hybrid"]["HitRate@10"], rel=1e-4) == 0.15
    assert pytest.approx(deltas["hybrid"]["MRR"], rel=1e-4) == 0.1125

    # regressed - file delta
    assert pytest.approx(deltas["regressed_ast"]["HitRate@10"], rel=1e-4) == -0.15


def test_render_markdown_report_content(sample_results: list[dict[str, object]]) -> None:
    report = render_markdown_report(sample_results, baseline_strategy="file", title="Test Evaluation")
    assert "# Test Evaluation" in report
    assert "**Baseline Strategy:** `file`" in report
    assert "| `file` |" in report
    assert "| `hybrid` |" in report
    assert "🏆" in report
    assert "🚀 **Improvement in `hybrid`**" in report
    assert "⚠️ **Regression in `regressed_ast`**" in report


def test_render_markdown_report_empty() -> None:
    report = render_markdown_report([])
    assert "*No evaluation results provided.*" in report


def test_main_cli_execution(tmp_path: Path, sample_results: list[dict[str, object]]) -> None:
    in_file = tmp_path / "bench.json"
    in_file.write_text(json.dumps(sample_results), encoding="utf-8")
    out_file = tmp_path / "report.md"

    # Run with file output
    code = main([str(in_file), "--output", str(out_file), "--baseline", "file"])
    assert code == 0
    assert out_file.exists()
    content = out_file.read_text(encoding="utf-8")
    assert "# Retrieval Benchmark Evaluation Report" in content

    # Non-existent input fails with 1
    code_fail = main([str(tmp_path / "missing.json")])
    assert code_fail == 1
