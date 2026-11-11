"""Check which candidate tasks are runnable: the PR's tests must FAIL on the commit
before the fix and PASS on the fixed commit (fail-to-pass).

Run from the repo root (issue-agent/), never from inside data/marimo:
    python3 dataset/verify_tasks.py --limit 3     # try a few first
    python3 dataset/verify_tasks.py               # the 'clean' pool (fix title, file not named)
    python3 dataset/verify_tasks.py --all         # every candidate task
Results are saved after each task, so you can stop and resume.
"""
import argparse
import json
import os
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

MARIMO = Path("data/marimo")
TASKS = Path("data/tasks_candidates.json")
OUT = Path("data/verified_tasks.json")
TIMEOUT = 900  # seconds per pytest run

# uv should use marimo's own environment, not this project's .venv
ENV = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}


def sh(cmd, **kw):
    return subprocess.run(cmd, cwd=MARIMO, env=ENV, capture_output=True, text=True, **kw)


def git(*args):
    p = sh(["git", *args])
    if p.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {p.stderr.strip()[:300]}")


def parse_junit(path):
    results = {}
    for tc in ET.parse(path).getroot().iter("testcase"):
        tid = f'{tc.get("classname")}::{tc.get("name")}'
        if tc.find("failure") is not None or tc.find("error") is not None:
            results[tid] = "fail"
        elif tc.find("skipped") is not None:
            results[tid] = "skip"
        else:
            results[tid] = "pass"
    return results


def run_tests(test_files):
    """Return (results dict or None, error string or None)."""
    with tempfile.TemporaryDirectory() as d:
        xml = Path(d) / "result.xml"
        cmd = ["uv", "run", "--python", "3.13", "--group", "test", "pytest", *test_files,
               "-q", "-p", "no:sugar", "-p", "no:cacheprovider", f"--junitxml={xml}"]
        try:
            p = sh(cmd, timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            return None, "timeout"
        if not xml.exists():
            return None, "no junit output: " + (p.stderr or p.stdout)[-300:]
        return parse_junit(xml), None


def verify(t):
    rec = {"pr": t["pr"], "issue": t["issue"], "verdict": None}
    merge = t["merge_commit_sha"]
    try:
        git("reset", "--hard", "-q")
        git("checkout", "-q", "--force", f"{merge}^1")
        git("checkout", merge, "--", *t["test_files"])
    except RuntimeError as e:
        rec.update(verdict="git_error", detail=str(e))
        return rec
    before, err = run_tests(t["test_files"])
    if err:
        rec.update(verdict="run_error_before", detail=err)
        return rec
    try:
        git("reset", "--hard", "-q")
        git("checkout", "-q", "--force", merge)
    except RuntimeError as e:
        rec.update(verdict="git_error", detail=str(e))
        return rec
    after, err = run_tests(t["test_files"])
    if err:
        rec.update(verdict="run_error_after", detail=err)
        return rec

    f2p = sorted(k for k, v in before.items() if v == "fail" and after.get(k) == "pass")
    still_failing = sorted(k for k, v in after.items() if v == "fail")
    rec.update(
        fail_to_pass=f2p,
        still_failing_after=still_failing,
        n_tests_before=len(before),
        n_tests_after=len(after),
    )
    if not f2p:
        rec["verdict"] = "no_fail_to_pass"
    elif still_failing:
        rec["verdict"] = "partial"
    else:
        rec["verdict"] = "ok"
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()

    # safety: git reset --hard must only ever run inside the marimo clone
    assert (MARIMO / ".git").exists(), "data/marimo is not a git clone; run from the repo root"
    assert MARIMO.resolve().name == "marimo" and MARIMO.resolve().parent.name == "data"

    tasks = json.loads(TASKS.read_text())
    if not args.all:
        tasks = [t for t in tasks if t["title_is_fix"] and not t["mentions_fix_location"]]
    if args.limit:
        tasks = tasks[: args.limit]

    done = {r["pr"]: r for r in json.loads(OUT.read_text())} if OUT.exists() else {}
    todo = [t for t in tasks if t["pr"] not in done]
    print(f"{len(tasks)} tasks selected, {len(done)} already verified, {len(todo)} to run")

    try:
        for i, t in enumerate(todo, 1):
            rec = verify(t)
            done[t["pr"]] = rec
            OUT.write_text(json.dumps(list(done.values()), indent=1))
            print(f"[{i}/{len(todo)}] PR {t['pr']} -> {rec['verdict']}", flush=True)
    finally:
        try:
            git("reset", "--hard", "-q")
            git("checkout", "-q", "main")
        except RuntimeError as e:
            print("could not return to main:", e)

    selected = {t["pr"] for t in tasks}
    print("\nverdicts for the selected tasks:")
    for v, n in Counter(r["verdict"] for r in done.values() if r["pr"] in selected).most_common():
        print(f"  {v:<20}{n}")


if __name__ == "__main__":
    main()