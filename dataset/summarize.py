"""Summarize dataset candidates and verification statistics.

Reads strictly from data/verified_tasks.json and data/tasks_candidates.json.
Never reads from tasks/ (preserving test set isolation).

Run from repository root:  python3 dataset/summarize.py
"""

import json
import sys
from collections import Counter
from pathlib import Path

DATA = Path("data")
VERIFIED_PATH = DATA / "verified_tasks.json"
CANDIDATES_PATH = DATA / "tasks_candidates.json"


def summarize() -> None:
    """Print benchmark summary metrics from candidate and verification artifacts."""
    if not VERIFIED_PATH.exists() or not CANDIDATES_PATH.exists():
        print(
            f"Error: Required data files missing ({VERIFIED_PATH} or {CANDIDATES_PATH}).",
            file=sys.stderr,
        )
        sys.exit(1)

    verified: list[dict] = json.loads(VERIFIED_PATH.read_text(encoding="utf-8"))
    candidates: list[dict] = json.loads(CANDIDATES_PATH.read_text(encoding="utf-8"))
    candidate_by_pr = {c["pr"]: c for c in candidates}

    print("==================================================")
    print("      REPO-ISSUE-AGENT DATASET SUMMARY STATS      ")
    print("==================================================")
    print(f"Total candidate tasks : {len(candidates)}")
    print(f"Total verified tasks  : {len(verified)}")
    print()

    # 1. Verdict counts
    verdict_counts = Counter(r.get("verdict", "unknown") for r in verified)
    print("--- 1. Verdict Counts ---")
    for verdict, count in verdict_counts.most_common():
        pct = 100 * count / len(verified) if verified else 0
        print(f"  {verdict:<22}: {count:>3} ({pct:>5.1f}%)")
    print()

    # 2. Files per task (only for ok / partial verified tasks)
    runnable = [r for r in verified if r.get("verdict") in ("ok", "partial")]
    files_counts = []
    for r in runnable:
        pr_id = r["pr"]
        if pr_id in candidate_by_pr:
            cand = candidate_by_pr[pr_id]
            n_files = len(cand.get("source_files", [])) + len(cand.get("test_files", []))
            files_counts.append(n_files)

    print(f"--- 2. Files Per Task (Runnable tasks: {len(runnable)}) ---")
    if files_counts:
        avg_files = sum(files_counts) / len(files_counts)
        print(f"  Mean files changed  : {avg_files:.2f}")
        print(f"  Min / Max files     : {min(files_counts)} / {max(files_counts)}")
        file_dist = Counter(files_counts)
        for n in sorted(file_dist):
            print(f"    {n} file(s) changed: {file_dist[n]:>3} tasks")
    print()

    # 3. Fail-to-pass tests per task
    f2p_counts = [len(r.get("fail_to_pass", [])) for r in runnable]
    print(f"--- 3. Fail-to-Pass Tests Per Task (Runnable tasks: {len(runnable)}) ---")
    if f2p_counts:
        avg_f2p = sum(f2p_counts) / len(f2p_counts)
        print(f"  Mean fail-to-pass   : {avg_f2p:.2f}")
        print(f"  Min / Max tests     : {min(f2p_counts)} / {max(f2p_counts)}")
        f2p_dist = Counter(f2p_counts)
        for n in sorted(f2p_dist):
            print(f"    {n} test(s) flipped : {f2p_dist[n]:>3} tasks")
    print()

    # 4. Label counts
    labels = [
        label
        for r in runnable
        if r["pr"] in candidate_by_pr
        for label in candidate_by_pr[r["pr"]].get("labels", [])
    ]
    print(f"--- 4. Issue Labels Distribution (Runnable tasks: {len(runnable)}) ---")
    for label, count in Counter(labels).most_common(12):
        print(f"  {label:<30}: {count:>3}")
    print("==================================================")


def main() -> None:
    summarize()


if __name__ == "__main__":
    main()
