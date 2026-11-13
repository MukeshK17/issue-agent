"""Git repository snapshot utilities.

Inspects repository code trees at specific commits without mutating working tree.
"""

import subprocess
from collections.abc import Callable
from pathlib import Path

# Future feature hook: Support remote git tree fetching or tarball cache directory


def list_files_at_commit(
    repo_path: Path,
    commit_sha: str,
    path_filter: Callable[[str], bool] | None = None,
) -> list[str]:
    """Return list of files tracked at a given commit."""
    cmd = ["git", "-C", str(repo_path), "ls-tree", "-r", "--name-only", commit_sha]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    all_files = proc.stdout.splitlines()
    if path_filter:
        return [f for f in all_files if path_filter(f)]
    return all_files


def read_file_at_commit(repo_path: Path, commit_sha: str, rel_path: str) -> str:
    """Read contents of a file at a specific commit via git show."""
    cmd = ["git", "-C", str(repo_path), "show", f"{commit_sha}:{rel_path}"]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return proc.stdout


def get_repo_snapshot(
    repo_path: Path,
    commit_sha: str,
    path_filter: Callable[[str], bool] | None = None,
) -> dict[str, str]:
    """Retrieve all matching source files and contents for a given commit."""
    # Future feature hook: Cache snapshot artifacts in data/cache/<commit_sha>.json
    files = list_files_at_commit(repo_path, commit_sha, path_filter)
    snapshot: dict[str, str] = {}
    for f in files:
        snapshot[f] = read_file_at_commit(repo_path, commit_sha, f)
    return snapshot
