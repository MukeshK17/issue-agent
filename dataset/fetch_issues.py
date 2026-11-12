"""Validate linked issues for candidate tasks and build data/tasks_candidates.json.

Run from the repo root:  python3 dataset/fetch_issues.py
"""

import json
from collections import Counter
from pathlib import Path
from typing import Any

import requests

# Support importing both as a package module and running directly as a script
try:
    from dataset.github_client import headers
except ImportError:
    from github_client import headers

# Future feature hook: Load these values from configs/<repo>.toml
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
        return json.loads(cache.read_text())
    r = requests.get(
        f"https://api.github.com/repos/{owner}/{repo}/issues/{n}",
        headers=headers,
        timeout=20,
    )
    data = None if r.status_code == 404 else r.json()
    if r.status_code not in (200, 404):
        r.raise_for_status()
    cache.write_text(json.dumps(data))
    return data


def fetch_issues(
    owner: str = OWNER,
    repo: str = REPO,
    data_dir: Path = DATA,
) -> list[dict[str, Any]]:
    """Validate linked issues and construct tasks_candidates.json."""
    issues_dir = data_dir / "issues"
    records = json.loads((data_dir / "pr_records.json").read_text())
    candidates = [
        r for r in records
        if r["issues_strong"] and r["n_files"] <= 5 and r["test_files"] and r["source_files"]
    ]
    print("candidate PRs:", len(candidates))

    # an issue number linked by many PRs is probably template junk
    link_counts = Counter(n for r in candidates for n in r["issues_strong"])
    print("issue numbers linked by 3+ PRs:", [n for n, c in link_counts.items() if c >= 3])

    tasks: list[dict[str, Any]] = []
    rejected: Counter[str] = Counter()
    for r in candidates:
        for n in r["issues_strong"]:
            issue = get_issue(n, issues_dir=issues_dir, owner=owner, repo=repo)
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

    (data_dir / "tasks_candidates.json").write_text(json.dumps(tasks, indent=1))
    print("tasks kept:", len(tasks))
    print("rejected:", dict(rejected))
    print("label counts:", Counter(l for t in tasks for l in t["labels"]).most_common(10))
    print("title_is_fix:", sum(t["title_is_fix"] for t in tasks))
    print("mentions_fix_location:", sum(t["mentions_fix_location"] for t in tasks))
    return tasks


def main() -> None:
    """Command-line entrypoint for fetching and filtering issues."""
    fetch_issues()


if __name__ == "__main__":
    main()
