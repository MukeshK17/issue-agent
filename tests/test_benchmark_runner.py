"""Offline unit tests for scripts/run_retrieval_benchmarks.py."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from scripts.run_retrieval_benchmarks import (
    format_comparison_markdown,
    main,
    run_benchmarks,
    validate_tasks_path,
)


def test_validate_tasks_path_prohibits_test_json() -> None:
    with pytest.raises(ValueError, match="strictly prohibited"):
        validate_tasks_path("tasks/test.json")

    with pytest.raises(ValueError, match="strictly prohibited"):
        validate_tasks_path("test.json")

    with pytest.raises(ValueError, match="strictly prohibited"):
        validate_tasks_path(Path("/data/test.json"))


def test_validate_tasks_path_allows_dev_json() -> None:
    p = validate_tasks_path("tasks/dev.json")
    assert p == Path("tasks/dev.json")


def test_format_comparison_markdown() -> None:
    mock_results = [
        {
            "strategy": "file",
            "tasks_evaluated": 10,
            "HitRate@1": 0.1,
            "HitRate@5": 0.4,
            "HitRate@10": 0.5,
            "Recall@1": 0.08,
            "Recall@5": 0.35,
            "Recall@10": 0.45,
            "MRR": 0.25,
        },
        {
            "strategy": "ast",
            "tasks_evaluated": 10,
            "HitRate@1": 0.2,
            "HitRate@5": 0.5,
            "HitRate@10": 0.6,
            "Recall@1": 0.15,
            "Recall@5": 0.45,
            "Recall@10": 0.55,
            "MRR": 0.35,
        },
    ]

    table = format_comparison_markdown(mock_results)
    assert "| Strategy | Tasks | HitRate@1 | HitRate@5 | HitRate@10 | Recall@1 | Recall@5 | Recall@10 | MRR |" in table
    assert "| file | 10 | 10.0% | 40.0% | 50.0% | 8.0% | 35.0% | 45.0% | 0.2500 |" in table
    assert "| ast | 10 | 20.0% | 50.0% | 60.0% | 15.0% | 45.0% | 55.0% | 0.3500 |" in table


def test_run_benchmarks_offline(tmp_path: Path) -> None:
    mock_metric = {
        "tasks_evaluated": 5,
        "HitRate@1": 0.2,
        "HitRate@5": 0.6,
        "HitRate@10": 0.8,
        "Recall@1": 0.2,
        "Recall@5": 0.5,
        "Recall@10": 0.7,
        "MRR": 0.4,
    }

    out_file = tmp_path / "results" / "comparison.md"

    with patch("scripts.run_retrieval_benchmarks.evaluate_retrieval", return_value=mock_metric) as mock_eval:
        results = run_benchmarks(
            tasks_path=tmp_path / "dev.json",
            strategies=["file", "ast"],
            limit=5,
            output_path=out_file,
        )

    assert len(results) == 2
    assert results[0]["strategy"] == "file"
    assert results[1]["strategy"] == "ast"
    assert mock_eval.call_count == 2
    assert out_file.exists()
    content = out_file.read_text(encoding="utf-8")
    assert "| file | 5 |" in content
    assert "| ast | 5 |" in content


def test_main_cli_execution(tmp_path: Path) -> None:
    cfg_file = tmp_path / "test.toml"
    cfg_file.write_text('[repository]\nowner="o"\nrepo="r"\n[paths]\nsource_prefix="s/"\ntest_prefix="t/"\n')
    out_file = tmp_path / "report.md"

    with patch("sys.argv", [
        "run_retrieval_benchmarks.py",
        "--config", str(cfg_file),
        "--tasks", str(tmp_path / "dev.json"),
        "--strategies", "file",
        "--limit", "2",
        "--output", str(out_file),
    ]), \
         patch("scripts.run_retrieval_benchmarks.load_config") as mock_cfg, \
         patch("scripts.run_retrieval_benchmarks.run_benchmarks") as mock_run:
        main()
        mock_cfg.assert_called_once_with(cfg_file)
        mock_run.assert_called_once()
        _, kwargs = mock_run.call_args
        assert kwargs["strategies"] == ["file"]
        assert kwargs["limit"] == 2
        assert kwargs["output_path"] == out_file
