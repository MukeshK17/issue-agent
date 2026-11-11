import json
import os
from collections import Counter
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv()
OWNER, REPO = "marimo-team", "marimo"
DATA = Path("data")
ISSUES_DIR = DATA / "issues"
ISSUES_DIR.mkdir(parents=True, exist_ok=True)

token = os.environ.get("GITHUB_TOKEN")
headers = {
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28",
}
if token:
    headers["Authorization"] = f"Bearer {token}"


def get_issue(n):
    cache = ISSUES_DIR / f"{n}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    r = requests.get(
        f"https://api.github.com/repos/{OWNER}/{REPO}/issues/{n}",
        headers=headers, timeout=20,
    )
    data = None if r.status_code == 404 else r.json()
    if r.status_code not in (200, 404):
        r.raise_for_status()
    cache.write_text(json.dumps(data))
    return data


records = json.loads((DATA / "pr_records.json").read_text())
candidates = [
    r for r in records
    if r["issues_strong"] and r["n_files"] <= 5 and r["test_files"] and r["source_files"]
]
print("candidate PRs:", len(candidates))

# an issue number linked by many PRs is probably template junk
link_counts = Counter(n for r in candidates for n in r["issues_strong"])
print("issue numbers linked by 3+ PRs:", [n for n, c in link_counts.items() if c >= 3])

tasks, rejected = [], Counter()
for r in candidates:
    for n in r["issues_strong"]:
        issue = get_issue(n)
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

(DATA / "tasks_candidates.json").write_text(json.dumps(tasks, indent=1))
print("tasks kept:", len(tasks))
print("rejected:", dict(rejected))
print("label counts:", Counter(l for t in tasks for l in t["labels"]).most_common(10))
print("title_is_fix:", sum(t["title_is_fix"] for t in tasks))
print("mentions_fix_location:", sum(t["mentions_fix_location"] for t in tasks))
