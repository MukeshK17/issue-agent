"""Collect recent merged PRs from a repo and count how many make usable tasks.

Usable = merged, not a bot, links to an issue, <= MAX_FILES files changed,
touches at least one Python test file.
Run from the repo root:  python3 dataset/fetch_prs.py
"""

import argparse
import json
import os
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

# Support importing both as a package module and running directly as a script
try:
    from dataset.config import RepoConfig, load_config
    from dataset.github_client import get, paged, token
except ImportError:
    from config import RepoConfig, load_config
    from github_client import get, paged, token

# Default fallback values (overridden by RepoConfig)
OWNER, REPO = "marimo-team", "marimo"
MAX_PRS = int(os.environ.get("MAX_PRS", "300"))  # how many merged non-bot PRs to examine
MAX_FILES = 5  # small fixes filter
DATA = Path("data")
FILES_DIR = DATA / "pr_files"
API = f"https://api.github.com/repos/{OWNER}/{REPO}"


# ---- Classification rules and regexes -------------------------------------
STRONG = re.compile(
    r"\b(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?)\b\s*:?\s*"
    r"(?:https://github\.com/[\w.-]+/[\w.-]+/issues/|[\w.-]+/[\w.-]+#|#)(\d+)",
    re.IGNORECASE,
)
WEAK = re.compile(r"#(\d+)")

PLACEHOLDERS = {123}


def is_bot(pr: dict[str, Any]) -> bool:
    """Check if the PR author is an automated bot account."""
    user = pr.get("user") or {}
    return user.get("type") == "Bot" or (user.get("login") or "").endswith("[bot]")


def changed_files(
    number: int,
    files_dir: Path = FILES_DIR,
    api: str = API,
) -> list[dict[str, Any]]:
    """Retrieve and cache the list of changed files for a given PR number."""
    files_dir.mkdir(parents=True, exist_ok=True)
    cache = files_dir / f"{number}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    files = [
        {"path": f["filename"], "status": f["status"]}
        for f in paged(f"{api}/pulls/{number}/files")
    ]
    cache.write_text(json.dumps(files))
    return files


def is_python_test(path: str) -> bool:
    """Determine if a file path belongs to Python tests."""
    return path.startswith("tests/") and path.endswith(".py")


def is_python_source(path: str) -> bool:
    """Determine if a file path belongs to Python application source."""
    return path.startswith("marimo/") and path.endswith(".py")


def linked_issues(
    pr: dict[str, Any],
    placeholders: set[int] | None = None,
) -> tuple[list[int], list[int]]:
    """Extract strong and weak linked issue numbers from PR title and body."""
    ph = placeholders if placeholders is not None else PLACEHOLDERS
    title = pr.get("title") or ""
    body = pr.get("body") or ""
    text = f"{title}\n{body}"
    pr_number = pr.get("number")

    strong = {int(n) for n in STRONG.findall(text)} - ph
    weak = {int(n) for n in WEAK.findall(title)} - strong - ph
    if pr_number is not None:
        weak.discard(pr_number)
    return sorted(strong), sorted(weak)


def count(label: str, pred: Callable[[dict[str, Any]], Any], records: list[dict[str, Any]]) -> int:
    """Print formatted proportion and count of records matching predicate."""
    n = sum(1 for r in records if pred(r))
    print(f"{label:<55}{n:>5}  ({100 * n / max(len(records), 1):.0f}%)")
    return n


def fetch_prs(
    owner: str | RepoConfig | None = None,
    repo: str | None = None,
    max_prs: int = MAX_PRS,
    max_files: int | None = None,
    data_dir: Path | None = None,
    *,
    config: RepoConfig | None = None,
) -> list[dict[str, Any]]:
    """Scan recent closed PRs, filter candidate tasks, and persist pr_records.json."""
    has_explicit_config = config is not None or isinstance(owner, RepoConfig)
    if isinstance(owner, RepoConfig):
        config = owner
        owner = None

    if config is None:
        config = load_config()

    resolved_owner = owner or config.repository.owner
    resolved_repo = repo or config.repository.repo
    if data_dir is not None:
        resolved_data_dir = data_dir
    elif has_explicit_config:
        resolved_data_dir = Path(config.paths.data_dir)
    else:
        resolved_data_dir = DATA

    resolved_placeholders = set(config.filters.placeholders)

    api = f"https://api.github.com/repos/{resolved_owner}/{resolved_repo}"
    resolved_data_dir.mkdir(parents=True, exist_ok=True)
    files_dir = resolved_data_dir / "pr_files"
    files_dir.mkdir(parents=True, exist_ok=True)

    prs = []
    for pr in paged(f"{api}/pulls", {"state": "closed", "sort": "created", "direction": "desc"}):
        if pr["merged_at"] and not is_bot(pr):
            prs.append(pr)
        if len(prs) >= max_prs:
            break
    print(f"merged non-bot PRs examined: {len(prs)}")

    records = []
    for i, pr in enumerate(prs, 1):
        files = changed_files(pr["number"], files_dir=files_dir, api=api)
        paths = [f["path"] for f in files]
        strong, weak = linked_issues(pr, placeholders=resolved_placeholders)
        test_files = [p for p in paths if config.is_python_test(p)]
        source_files = [p for p in paths if config.is_python_source(p)]
        other_files = [p for p in paths if not config.is_python_test(p) and not config.is_python_source(p)]

        records.append({
            "pr": pr["number"],
            "title": pr["title"],
            "body": pr.get("body") or "",
            "agent_authored": "authored by a coding agent" in (pr.get("body") or "").lower(),
            "author": pr["user"]["login"],
            "merged_at": pr["merged_at"],
            "base_sha": pr["base"]["sha"],
            "merge_commit_sha": pr["merge_commit_sha"],
            "issues_strong": strong,
            "issues_weak": weak,
            "n_files": len(paths),
            "test_files": test_files,
            "source_files": source_files,
            "other_files": other_files,
        })
        if i % 25 == 0:
            print(
                f"  {i}/{len(prs)} done, rate limit left: ",
                get(f"{api}").headers.get("X-RateLimit-Remaining"),
            )

    (resolved_data_dir / "pr_records.json").write_text(json.dumps(records, indent=1), encoding="utf-8")
    return records


def main() -> None:
    """Command-line entrypoint for fetching and analyzing PRs."""
    parser = argparse.ArgumentParser(description="Fetch PRs and build candidate records.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/marimo.toml"),
        help="Path to repository TOML configuration file",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    print("token loaded:", token is not None)
    print(f"repository  : {config.repository.owner}/{config.repository.repo}")
    records = fetch_prs(config=config)

    max_files = config.filters.max_files

    print()
    count("a) strong issue link (fixes/closes/resolves #N)", lambda r: r["issues_strong"], records)
    count(
        "a') any link (strong or weak #N in title)",
        lambda r: r["issues_strong"] or r["issues_weak"],
        records,
    )
    count(f"b) <= {max_files} files changed", lambda r: r["n_files"] <= max_files, records)
    count("c) touches a Python test", lambda r: r["test_files"], records)
    count("   touches Python source", lambda r: r["source_files"], records)
    print()
    count(
        "USABLE (strong link + b + c + source)",
        lambda r: r["issues_strong"]
        and r["n_files"] <= max_files
        and r["test_files"]
        and r["source_files"],
        records,
    )
    count(
        "USABLE, lenient (any link + b + c + source)",
        lambda r: (r["issues_strong"] or r["issues_weak"])
        and r["n_files"] <= max_files
        and r["test_files"]
        and r["source_files"],
        records,
    )


if __name__ == "__main__":
    main()
