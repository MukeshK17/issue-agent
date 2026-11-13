"""Unit tests for retrieval/snapshot.py."""

import subprocess
from pathlib import Path

from retrieval.snapshot import (
    get_repo_snapshot,
    list_files_at_commit,
    read_file_at_commit,
)


def test_snapshot_on_current_repo() -> None:
    repo_path = Path(".")
    commit_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    files = list_files_at_commit(repo_path, commit_sha, path_filter=lambda p: p == "pytest.ini")
    assert files == ["pytest.ini"]

    content = read_file_at_commit(repo_path, commit_sha, "pytest.ini")
    assert "testpaths = tests" in content

    snapshot = get_repo_snapshot(repo_path, commit_sha, path_filter=lambda p: p == "pytest.ini")
    assert "pytest.ini" in snapshot
    assert "testpaths = tests" in snapshot["pytest.ini"]
