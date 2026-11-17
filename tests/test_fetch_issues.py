"""Offline unit tests for dataset/fetch_issues.py."""

import json
from pathlib import Path

from dataset.config import PathSettings, RepoConfig, RepositorySettings, load_config
from dataset.fetch_issues import fetch_issues, get_issue


def test_get_issue_from_cache(tmp_path: Path) -> None:
    """Ensure get_issue reads from cache without network calls."""
    issues_dir = tmp_path / "issues"
    issues_dir.mkdir(parents=True, exist_ok=True)
    cached_payload = {"number": 101, "title": "Cached Issue", "body": "Some description"}
    (issues_dir / "101.json").write_text(json.dumps(cached_payload), encoding="utf-8")

    result = get_issue(101, issues_dir=issues_dir)
    assert result == cached_payload


def test_fetch_issues_offline(tmp_path: Path) -> None:
    """Test fetch_issues pipeline end-to-end with local mock records and config."""
    # 1. Setup mock pr_records.json matching fetch_prs schema
    pr_records = [
        {
            "pr": 1001,
            "title": "Fix crash (fix #501)",
            "merge_commit_sha": "abc1234",
            "base_sha": "def5678",
            "n_files": 2,
            "test_files": ["tests/test_sample.py"],
            "source_files": ["marimo/sample.py"],
            "issues_strong": [501],
            "issues_weak": [],
            "merged_at": "2024-01-02T10:00:00Z",
        },
        {
            # Excluded: n_files > max_files (5)
            "pr": 1002,
            "title": "Large refactor (fix #502)",
            "merge_commit_sha": "fff1111",
            "base_sha": "eee2222",
            "n_files": 12,
            "test_files": ["tests/test_big.py"],
            "source_files": ["marimo/big.py"],
            "issues_strong": [502],
            "issues_weak": [],
            "merged_at": "2024-01-02T10:00:00Z",
        },
        {
            # Excluded: no strong linked issue
            "pr": 1003,
            "title": "Minor cleanup",
            "merge_commit_sha": "1112223",
            "base_sha": "4445556",
            "n_files": 1,
            "test_files": ["tests/test_x.py"],
            "source_files": ["marimo/x.py"],
            "issues_strong": [],
            "issues_weak": [],
            "merged_at": "2024-01-02T10:00:00Z",
        },
    ]
    (tmp_path / "pr_records.json").write_text(json.dumps(pr_records), encoding="utf-8")

    # 2. Setup mock issues cache
    issues_dir = tmp_path / "issues"
    issues_dir.mkdir(parents=True, exist_ok=True)
    issue_payload = {
        "number": 501,
        "title": "Null pointer on startup",
        "body": "App crashes on launch\n### Environment\nOS: Linux",
        "created_at": "2024-01-01T10:00:00Z",
        "labels": [{"name": "bug"}, {"name": "priority:high"}],
    }
    (issues_dir / "501.json").write_text(json.dumps(issue_payload), encoding="utf-8")

    config = load_config()
    tasks = fetch_issues(config=config, data_dir=tmp_path)

    # 3. Assert candidate selection and schema
    assert len(tasks) == 1
    task = tasks[0]
    assert task["pr"] == 1001
    assert task["issue"] == 501
    assert task["issue_title"] == "Null pointer on startup"
    assert task["issue_body"] == "App crashes on launch\n"
    assert task["labels"] == ["bug", "priority:high"]
    assert task["merge_commit_sha"] == "abc1234"
    assert task["base_sha"] == "def5678"
    assert task["issue_created_at"] == "2024-01-01T10:00:00Z"
    assert task["merged_at"] == "2024-01-02T10:00:00Z"
    assert task["title_is_fix"] is True

    # 4. Verify tasks_candidates.json was created on disk
    candidates_file = tmp_path / "tasks_candidates.json"
    assert candidates_file.exists()
    saved = json.loads(candidates_file.read_text(encoding="utf-8"))
    assert len(saved) == 1
    assert saved[0]["pr"] == 1001


def test_fetch_issues_resolves_config_data_dir(tmp_path: Path) -> None:
    """Verify that fetch_issues resolves data_dir from RepoConfig.paths.data_dir."""
    custom_data_dir = tmp_path / "custom_data"
    custom_data_dir.mkdir(parents=True, exist_ok=True)
    (custom_data_dir / "issues").mkdir(parents=True, exist_ok=True)

    pr_records = [
        {
            "pr": 2001,
            "title": "Fix issue (fix #601)",
            "merge_commit_sha": "sha1",
            "base_sha": "sha0",
            "n_files": 1,
            "test_files": ["tests/test_x.py"],
            "source_files": ["marimo/x.py"],
            "issues_strong": [601],
            "issues_weak": [],
            "merged_at": "2024-01-02T10:00:00Z",
        }
    ]
    (custom_data_dir / "pr_records.json").write_text(json.dumps(pr_records), encoding="utf-8")
    issue_payload = {
        "number": 601,
        "title": "Sample bug",
        "body": "Bug description",
        "created_at": "2024-01-01T10:00:00Z",
        "labels": [],
    }
    (custom_data_dir / "issues" / "601.json").write_text(json.dumps(issue_payload), encoding="utf-8")

    custom_config = RepoConfig(
        repository=RepositorySettings(owner="custom-org", repo="custom-repo"),
        paths=PathSettings(source_prefix="src/", test_prefix="tests/", data_dir=str(custom_data_dir)),
    )

    tasks = fetch_issues(config=custom_config)
    assert len(tasks) == 1
    assert (custom_data_dir / "tasks_candidates.json").exists()
