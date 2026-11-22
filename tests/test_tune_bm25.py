"""Offline unit tests for evals/tune_bm25.py."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from dataset.config import PathSettings, RepoConfig, RepositorySettings
from evals.tune_bm25 import (
    evaluate_grid_point,
    main,
    run_grid_search,
    validate_tasks_path,
)


def test_validate_tasks_path_rejects_test_json() -> None:
    with pytest.raises(ValueError, match="strictly prohibited"):
        validate_tasks_path("tasks/test.json")

    with pytest.raises(ValueError, match="strictly prohibited"):
        validate_tasks_path(Path("data/test.json"))


def test_validate_tasks_path_allows_dev() -> None:
    assert validate_tasks_path("tasks/dev.json") == Path("tasks/dev.json")


def test_evaluate_grid_point_empty() -> None:
    res = evaluate_grid_point([], k1=1.5, b=0.75)
    assert res["k1"] == 1.5
    assert res["b"] == 0.75
    assert res["score"] == 0.0


def test_run_grid_search_offline(tmp_path: Path) -> None:
    tasks = [
        {
            "pr": 101,
            "base_sha": "sha101",
            "issue_title": "Fix chart export",
            "issue_body": "Export fails in exporter.py",
            "source_files": ["src/exporter.py"],
        }
    ]
    tasks_file = tmp_path / "dev.json"
    tasks_file.write_text(json.dumps(tasks), encoding="utf-8")

    out_file = tmp_path / "grid_results.json"
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / ".git").mkdir()

    cfg = RepoConfig(
        repository=RepositorySettings(owner="o", repo="r"),
        paths=PathSettings(source_prefix="src/", test_prefix="tests/", data_dir=str(repo_dir)),
    )

    mock_snapshot = {
        "src/exporter.py": "def export_chart():\n    return True\n",
        "src/parser.py": "def parse():\n    pass\n",
    }

    with patch("evals.tune_bm25.get_repo_snapshot", return_value=mock_snapshot) as mock_snap:
        results = run_grid_search(
            tasks_path=tasks_file,
            repo_path=repo_dir,
            k1_values=[1.2, 1.5],
            b_values=[0.5, 0.75],
            config=cfg,
            output_path=out_file,
        )

    # Pre-indexing should only call snapshot once for this 1 task despite 4 grid points
    assert mock_snap.call_count == 1

    assert len(results) == 4
    # All combinations evaluated
    assert all("score" in r and "Recall@1" in r for r in results)
    # Output file saved
    assert out_file.exists()
    loaded_out = json.loads(out_file.read_text(encoding="utf-8"))
    assert len(loaded_out) == 4


def test_main_cli(tmp_path: Path) -> None:
    cfg_file = tmp_path / "cfg.toml"
    cfg_file.write_text('[repository]\nowner="o"\nrepo="r"\n[paths]\nsource_prefix="s/"\ntest_prefix="t/"\n')
    tasks_file = tmp_path / "dev.json"
    tasks_file.write_text("[]")

    with patch("sys.argv", [
        "tune_bm25.py",
        "--config", str(cfg_file),
        "--tasks", str(tasks_file),
        "--k1", "1.5",
        "--b", "0.75",
        "--limit", "1",
    ]), \
         patch("evals.tune_bm25.load_config") as mock_load, \
         patch("evals.tune_bm25.run_grid_search") as mock_search:
        main()
        mock_load.assert_called_once_with(cfg_file)
        mock_search.assert_called_once()
        _, kwargs = mock_search.call_args
        assert kwargs["k1_values"] == [1.5]
        assert kwargs["b_values"] == [0.75]
