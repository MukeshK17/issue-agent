"""Offline unit tests for evals/eval_retrieval.py."""

import json
from pathlib import Path
from unittest.mock import patch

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

