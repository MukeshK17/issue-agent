"""Validate linked issues for candidate tasks and build data/tasks_candidates.json.

Run from the repo root:  python3 dataset/fetch_issues.py
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import requests

# Support importing both as a package module and running directly as a script
try:
    from dataset.config import RepoConfig, load_config
    from dataset.github_client import headers
except ImportError:
    from config import RepoConfig, load_config
    from github_client import headers

# Default fallback values (overridden by RepoConfig)
OWNER, REPO = "marimo-team", "marimo"
DATA = Path("data")
ISSUES_DIR = DATA / "issues"


def get_issue(
    n: int,
    issues_dir: Path = ISSUES_DIR,
    owner: str = OWNER,
    repo: str = REPO,
) -> dict[str, Any] | None:
    """Fetch issue metadata from GitHub API or local disk cache."""
    issues_dir.mkdir(parents=True, exist_ok=True)
    cache = issues_dir / f"{n}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    r = requests.get(
        f"https://api.github.com/repos/{owner}/{repo}/issues/{n}",
        headers=headers,
        timeout=20,
    )
    data = None if r.status_code == 404 else r.json()
    if r.status_code not in (200, 404):
        r.raise_for_status()
    cache.write_text(json.dumps(data), encoding="utf-8")
    return data


def fetch_issues(
    config: RepoConfig | None = None,
    owner: str | None = None,
    repo: str | None = None,
    data_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Validate linked issues and construct tasks_candidates.json."""
    has_explicit_config = config is not None
    if config is None:
        config = load_config()

    resolved_owner = owner or config.repository.owner
    resolved_repo = repo or config.repository.repo
    resolved_max_files = config.filters.max_files
    if data_dir is not None:
        resolved_data_dir = data_dir
    elif has_explicit_config:
        resolved_data_dir = Path(config.paths.data_dir)
    else:
        resolved_data_dir = DATA

    issues_dir = resolved_data_dir / "issues"
    records = json.loads((resolved_data_dir / "pr_records.json").read_text(encoding="utf-8"))
    candidates = [
        r for r in records
        if r["issues_strong"] and r["n_files"] <= resolved_max_files and r["test_files"] and r["source_files"]
    ]
    print("candidate PRs:", len(candidates))

    # an issue number linked by many PRs is probably template junk
    link_counts = Counter(n for r in candidates for n in r["issues_strong"])
    print("issue numbers linked by 3+ PRs:", [n for n, c in link_counts.items() if c >= 3])

    tasks: list[dict[str, Any]] = []
    rejected: Counter[str] = Counter()
    for r in candidates:
        for n in r["issues_strong"]:
            issue = get_issue(n, issues_dir=issues_dir, owner=resolved_owner, repo=resolved_repo)
            if issue is None:
                rejected["issue not found"] += 1
            elif "pull_request" in issue:
                rejected["number is a PR, not an issue"] += 1
            elif issue["created_at"] >= r["merged_at"]:
                rejected["issue created after the fix"] += 1
            else:
                body = issue["body"] or ""
                clean_body = body.split("### Environment")[0]  # drop the package-list noise
                tasks.append({
                    "pr": r["pr"],
                    "issue": n,
                    "issue_title": issue["title"],
                    "issue_body": clean_body,
                    "title_is_fix": r["title"].lower().startswith(("fix", "bug")),
                    "mentions_fix_location": any(
                        p in clean_body or Path(p).name in clean_body for p in r["source_files"]
                    ),
                    "labels": [l["name"] for l in issue["labels"]],
                    "issue_created_at": issue["created_at"],
                    "pr_title": r["title"],
                    "merged_at": r["merged_at"],
                    "base_sha": r["base_sha"],
                    "merge_commit_sha": r["merge_commit_sha"],
                    "test_files": r["test_files"],
                    "source_files": r["source_files"],
                })
                break  # keep the first valid issue for this PR

    (resolved_data_dir / "tasks_candidates.json").write_text(json.dumps(tasks, indent=1), encoding="utf-8")
    print("tasks kept:", len(tasks))
    print("rejected:", dict(rejected))
    print("label counts:", Counter(l for t in tasks for l in t["labels"]).most_common(10))
    print("title_is_fix:", sum(t["title_is_fix"] for t in tasks))
    print("mentions_fix_location:", sum(t["mentions_fix_location"] for t in tasks))
    return tasks


def main() -> None:
    """Command-line entrypoint for fetching and filtering issues."""
    parser = argparse.ArgumentParser(description="Validate linked issues and construct tasks_candidates.json.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/marimo.toml"),
        help="Path to repository configuration TOML file",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    print(f"repository  : {config.repository.owner}/{config.repository.repo}")
    fetch_issues(config=config)


if __name__ == "__main__":
    main()
