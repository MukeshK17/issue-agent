"""Offline unit tests for evals/eval_retrieval.py."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from dataset.config import PathSettings, RepoConfig, RepositorySettings
from evals.eval_retrieval import chunk_whole_file, evaluate_retrieval


def test_chunk_whole_file() -> None:
    content = "import os\n\ndef add(a, b):\n    return a + b\n"
    chunks = chunk_whole_file("marimo/math.py", content)
    assert len(chunks) == 1
    assert chunks[0].path == "marimo/math.py"
    assert chunks[0].start_line == 1
    assert chunks[0].end_line == 4
    assert chunks[0].kind == "file"
    assert chunks[0].content == content


def test_evaluate_retrieval_offline(tmp_path: Path) -> None:
    tasks = [
        {
            "pr": 999,
            "base_sha": "base123",
            "issue_title": "Fix router crash",
            "issue_body": "Router raises AttributeError",
            "source_files": ["src/router.py"],
        }
    ]
    tasks_file = tmp_path / "dev.json"
    tasks_file.write_text(json.dumps(tasks), encoding="utf-8")

    custom_config = RepoConfig(
        repository=RepositorySettings(owner="custom-org", repo="custom-repo"),
        paths=PathSettings(source_prefix="src/", test_prefix="tests/", data_dir=str(tmp_path)),
    )

    mock_snapshot = {
        "src/router.py": "class Router:\n    def route(self):\n        pass\n",
        "src/utils.py": "def helper():\n    return 42\n",
    }

    repo_dir = tmp_path / "repo"
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / ".git").mkdir()

    with patch("evals.eval_retrieval.get_repo_snapshot", return_value=mock_snapshot) as mock_snap:
        metrics = evaluate_retrieval(
            tasks_path=tasks_file,
            repo_path=repo_dir,
            strategy="file",
            config=custom_config,
        )

    # Verify that get_repo_snapshot was called with config.is_python_source
    mock_snap.assert_called_once()
    _, kwargs = mock_snap.call_args
    assert kwargs["path_filter"] == custom_config.is_python_source

    assert metrics["Recall@1"] == 1.0
    assert metrics["HitRate@1"] == 1.0
    assert metrics["MRR"] == 1.0


def test_evaluate_retrieval_resolves_configured_repo_path(tmp_path: Path) -> None:
    tasks = [
        {
            "pr": 888,
            "base_sha": "base456",
            "issue_title": "Title",
            "issue_body": "Body",
            "source_files": ["src/app.py"],
        }
    ]
    tasks_file = tmp_path / "dev.json"
    tasks_file.write_text(json.dumps(tasks), encoding="utf-8")

    repo_dir = tmp_path / "custom_repo"
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / ".git").mkdir()

    custom_config = RepoConfig(
        repository=RepositorySettings(owner="custom-org", repo="custom-repo"),
        paths=PathSettings(source_prefix="src/", test_prefix="tests/", data_dir=str(repo_dir)),
    )

    with patch("evals.eval_retrieval.get_repo_snapshot", return_value={"src/app.py": "def Title():\n    Body = 1\n"}):
        metrics = evaluate_retrieval(tasks_path=tasks_file, config=custom_config)
    assert metrics["Recall@1"] == 1.0


def test_evaluate_retrieval_writes_structured_output_json(tmp_path: Path) -> None:
    tasks = [
        {
            "task_id": "marimo-task-1",
            "pr": 777,
            "base_sha": "base777",
            "issue_title": "Fix slider component",
            "issue_body": "Slider does not update value",
            "source_files": ["src/ui/slider.py"],
        }
    ]
    tasks_file = tmp_path / "dev.json"
    tasks_file.write_text(json.dumps(tasks), encoding="utf-8")

    repo_dir = tmp_path / "repo"
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / ".git").mkdir()

    custom_config = RepoConfig(
        repository=RepositorySettings(owner="custom-org", repo="custom-repo"),
        paths=PathSettings(source_prefix="src/", test_prefix="tests/", data_dir=str(repo_dir)),
    )

    mock_snapshot = {
        "src/ui/slider.py": "class Slider:\n    def update(self):\n        pass\n",
        "src/ui/button.py": "class Button:\n    pass\n",
    }

    out_file = tmp_path / "results" / "dev_retrieval.json"

    with patch("evals.eval_retrieval.get_repo_snapshot", return_value=mock_snapshot):
        metrics = evaluate_retrieval(
            tasks_path=tasks_file,
            repo_path=repo_dir,
            strategy="ast",
            config=custom_config,
            output_path=out_file,
        )

    assert metrics["Recall@1"] == 1.0
    assert metrics["tasks_evaluated"] == 1
    assert out_file.exists()
    data = json.loads(out_file.read_text(encoding="utf-8"))

    # Verify summary section
    assert "summary" in data
    assert data["summary"]["tasks_evaluated"] == 1
    assert data["summary"]["strategy"] == "ast"
    assert "duration_seconds" in data["summary"]
    assert data["summary"]["Recall@1"] == 1.0
    assert data["summary"]["MRR"] == 1.0
    assert data["summary"]["recall@1"] == 1.0
    assert data["summary"]["recall@5"] == 1.0
    assert data["summary"]["recall@10"] == 1.0
    assert data["summary"]["mrr"] == 1.0

    # Verify per-task breakdown
    assert "tasks" in data
    assert len(data["tasks"]) == 1
    task_res = data["tasks"][0]
    assert task_res["task_id"] == "marimo-task-1"
    assert task_res["pr"] == 777
    assert task_res["issue_title"] == "Fix slider component"
    assert task_res["issue_body"] == "Slider does not update value"
    assert task_res["ground_truth_files"] == ["src/ui/slider.py"]
    assert task_res["first_hit_rank"] == 1
    assert task_res["hit@1"] == 1.0
    assert task_res["recall@1"] == 1.0
    assert "src/ui/slider.py" in task_res["top_k_retrieved_files"]


def test_main_cli_output_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from evals.eval_retrieval import main

    out_file = tmp_path / "cli_out.json"
    cfg_file = tmp_path / "test.toml"
    cfg_file.write_text(
        """
[repository]
owner = "test-owner"
repo = "test-repo"

[paths]
source_prefix = "src/"
test_prefix = "tests/"
""",
        encoding="utf-8",
    )

    with patch("evals.eval_retrieval.load_config") as mock_load, patch(
        "evals.eval_retrieval.evaluate_retrieval"
    ) as mock_eval:
        monkeypatch.setattr(
            "sys.argv",
            ["eval_retrieval.py", "--config", str(cfg_file), "--strategy", "file", "--output", str(out_file)],
        )
        main()
        mock_load.assert_called_once_with(cfg_file)
        mock_eval.assert_called_once()
        _, kwargs = mock_eval.call_args
        assert kwargs["strategy"] == "file"
        assert kwargs["output_path"] == out_file


def test_evaluate_retrieval_does_not_print_duration_without_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tasks = [
        {
            "pr": 778,
            "base_sha": "base778",
            "issue_title": "Fix input component",
            "issue_body": "Input does not update value",
            "source_files": ["src/ui/input.py"],
        }
    ]
    tasks_file = tmp_path / "dev.json"
    tasks_file.write_text(json.dumps(tasks), encoding="utf-8")

    repo_dir = tmp_path / "repo"
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / ".git").mkdir()

    custom_config = RepoConfig(
        repository=RepositorySettings(owner="custom-org", repo="custom-repo"),
        paths=PathSettings(source_prefix="src/", test_prefix="tests/", data_dir=str(repo_dir)),
    )

    mock_snapshot = {
        "src/ui/input.py": "class Input:\n    def update(self):\n        pass\n",
    }

    with patch("evals.eval_retrieval.get_repo_snapshot", return_value=mock_snapshot):
        evaluate_retrieval(tasks_path=tasks_file, repo_path=repo_dir, strategy="ast", config=custom_config)

    stdout = capsys.readouterr().out
    assert "Duration        :" not in stdout


def test_evaluate_retrieval_with_query_expansion(tmp_path: Path) -> None:
    tasks = [
        {
            "pr": 999,
            "base_sha": "base123",
            "issue_title": "Traceback bug",
            "issue_body": "File 'src/router.py', line 12, in route\nAttributeError: foo",
            "source_files": ["src/router.py"],
        }
    ]
    tasks_file = tmp_path / "dev.json"
    tasks_file.write_text(json.dumps(tasks), encoding="utf-8")

    custom_config = RepoConfig(
        repository=RepositorySettings(owner="custom-org", repo="custom-repo"),
        paths=PathSettings(source_prefix="src/", test_prefix="tests/", data_dir=str(tmp_path)),
    )

    mock_snapshot = {
        "src/router.py": "class Router:\n    def route(self):\n        pass\n",
    }

    repo_dir = tmp_path / "repo"
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / ".git").mkdir()

    with patch("evals.eval_retrieval.get_repo_snapshot", return_value=mock_snapshot):
        metrics = evaluate_retrieval(
            tasks_path=tasks_file,
            repo_path=repo_dir,
            strategy="file",
            config=custom_config,
            query_expansion=True,
        )

    assert metrics["Recall@1"] == 1.0


def test_main_cli_query_expansion_flag(tmp_path: Path) -> None:
    from evals.eval_retrieval import main

    cfg_file = tmp_path / "custom.toml"
    cfg_file.write_text('[repository]\nowner="org"\nrepo="repo"\n[paths]\nsource_prefix="s/"\ntest_prefix="t/"\n')

    with patch("sys.argv", ["eval_retrieval.py", "--config", str(cfg_file), "--query-expansion"]), \
         patch("evals.eval_retrieval.load_config") as mock_load, \
         patch("evals.eval_retrieval.evaluate_retrieval") as mock_eval:
        main()
        mock_load.assert_called_once_with(cfg_file)
        mock_eval.assert_called_once()
        _, kwargs = mock_eval.call_args
        assert kwargs["query_expansion"] is True


def test_evaluate_retrieval_hybrid_strategy(tmp_path: Path) -> None:
    tasks = [
        {
            "pr": 1001,
            "base_sha": "base1001",
            "issue_title": "Fix calculator division",
            "issue_body": "divide raises ZeroDivisionError",
            "source_files": ["src/calculator.py"],
        }
    ]
    tasks_file = tmp_path / "dev.json"
    tasks_file.write_text(json.dumps(tasks), encoding="utf-8")

    custom_config = RepoConfig(
        repository=RepositorySettings(owner="custom-org", repo="custom-repo"),
        paths=PathSettings(source_prefix="src/", test_prefix="tests/", data_dir=str(tmp_path)),
    )

    mock_snapshot = {
        "src/calculator.py": "def divide(a, b):\n    return a / b\n",
        "src/printer.py": "def print_val(x):\n    print(x)\n",
    }

    repo_dir = tmp_path / "repo"
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / ".git").mkdir()

    with patch("evals.eval_retrieval.get_repo_snapshot", return_value=mock_snapshot):
        metrics = evaluate_retrieval(
            tasks_path=tasks_file,
            repo_path=repo_dir,
            strategy="hybrid",
            config=custom_config,
        )

    assert metrics["Recall@1"] == 1.0
    assert metrics["HitRate@1"] == 1.0



