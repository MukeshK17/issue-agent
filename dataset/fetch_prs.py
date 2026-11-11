"""Collect recent merged PRs from a repo and count how many make usable tasks.

Usable = merged, not a bot, links to an issue, <= MAX_FILES files changed,
touches at least one Python test file.
Run from the repo root:  python3 dataset/fetch_prs.py
"""
import json
import os
import re
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv()

OWNER, REPO = "marimo-team", "marimo"
MAX_PRS = int(os.environ.get("MAX_PRS", "300"))   # how many merged non-bot PRs to examine
MAX_FILES = 5                                   # task 8 filter: small fixes only
DATA = Path("data")
FILES_DIR = DATA / "pr_files"
FILES_DIR.mkdir(parents=True, exist_ok=True)

token = os.environ.get("GITHUB_TOKEN")
headers = {
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28",
}
if token:
    headers["Authorization"] = f"Bearer {token}"
print("token loaded:", token is not None)

API = f"https://api.github.com/repos/{OWNER}/{REPO}"


def get(url, params=None):
    r = requests.get(url, headers=headers, params=params, timeout=20)
    r.raise_for_status()
    return r


def paged(url, params=None, limit=None):
    """Yield items across pages, following the Link header."""
    params = dict(params or {}, per_page=100)
    n = 0
    while url:
        r = get(url, params)
        for item in r.json():
            yield item
            n += 1
            if limit and n >= limit:
                return
        url = r.links.get("next", {}).get("url")
        params = None  # the 'next' url already carries the query string


# ---- 1. merged, non-bot PRs, newest first ---------------------------------
def is_bot(pr):
    return pr["user"]["type"] == "Bot" or pr["user"]["login"].endswith("[bot]")


prs = []
for pr in paged(f"{API}/pulls", {"state": "closed", "sort": "created", "direction": "desc"}):
    if pr["merged_at"] and not is_bot(pr):
        prs.append(pr)
    if len(prs) >= MAX_PRS:
        break
print(f"merged non-bot PRs examined: {len(prs)}")


# ---- 2. changed files per PR (cached on disk) -----------------------------
def changed_files(number):
    cache = FILES_DIR / f"{number}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    files = [
        {"path": f["filename"], "status": f["status"]}
        for f in paged(f"{API}/pulls/{number}/files")
    ]
    cache.write_text(json.dumps(files))
    return files


# ---- 3. classification rules ----------------------------------------------
def is_python_test(path):
    return path.startswith("tests/") and path.endswith(".py")


def is_python_source(path):
    return path.startswith("marimo/") and path.endswith(".py")


STRONG = re.compile(
    r"\b(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?)\b\s*:?\s*"
    r"(?:https://github\.com/[\w.-]+/[\w.-]+/issues/|[\w.-]+/[\w.-]+#|#)(\d+)",
    re.IGNORECASE,
)
WEAK = re.compile(r"#(\d+)")

PLACEHOLDERS = {123}

def linked_issues(pr):
    text = f"{pr['title']}\n{pr.get('body') or ''}"
    strong = {int(n) for n in STRONG.findall(text)} - PLACEHOLDERS
    weak = {int(n) for n in WEAK.findall(pr["title"])} - strong - {pr["number"]} - PLACEHOLDERS
    return sorted(strong), sorted(weak)


# ---- 4. build records ------------------------------------------------------
records = []
for i, pr in enumerate(prs, 1):
    files = changed_files(pr["number"])
    paths = [f["path"] for f in files]
    strong, weak = linked_issues(pr)
    records.append({
        "pr": pr["number"],
        "title": pr["title"],
        "body": pr.get("body") or "",
        "agent_authored": "authored by a coding agent" in (pr.get("body") or "").lower(),
        "author": pr["user"]["login"],
        "merged_at": pr["merged_at"],
        "base_sha": pr["base"]["sha"],          # check later if this is the right 'before' commit
        "merge_commit_sha": pr["merge_commit_sha"],
        "issues_strong": strong,
        "issues_weak": weak,
        "n_files": len(paths),
        "test_files": [p for p in paths if is_python_test(p)],
        "source_files": [p for p in paths if is_python_source(p)],
        "other_files": [p for p in paths if not is_python_test(p) and not is_python_source(p)],
    })
    if i % 25 == 0:
        print(f"  {i}/{len(prs)} done, rate limit left: ",
              get(f"{API}").headers.get("X-RateLimit-Remaining"))

(DATA / "pr_records.json").write_text(json.dumps(records, indent=1))


# ---- 5. counts -------------------------------------------------------------
def count(label, pred):
    n = sum(1 for r in records if pred(r))
    print(f"{label:<55}{n:>5}  ({100 * n / max(len(records), 1):.0f}%)")
    return n


print()
count("a) strong issue link (fixes/closes/resolves #N)", lambda r: r["issues_strong"])
count("a') any link (strong or weak #N in title)", lambda r: r["issues_strong"] or r["issues_weak"])
count(f"b) <= {MAX_FILES} files changed", lambda r: r["n_files"] <= MAX_FILES)
count("c) touches a Python test", lambda r: r["test_files"])
count("   touches Python source", lambda r: r["source_files"])
print()
count("USABLE (strong link + b + c + source)",
      lambda r: r["issues_strong"] and r["n_files"] <= MAX_FILES and r["test_files"] and r["source_files"])
count("USABLE, lenient (any link + b + c + source)",
      lambda r: (r["issues_strong"] or r["issues_weak"]) and r["n_files"] <= MAX_FILES
      and r["test_files"] and r["source_files"])

