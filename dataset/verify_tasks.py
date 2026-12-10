"""Check which candidate tasks are runnable: tests from the PR must NOT pass on the
commit before the fix and must PASS on the fixed commit (fail-to-pass).

A test that cannot even be collected before the fix (e.g. ImportError) counts as
not passing, so it can flip to pass after the fix.

"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dataset.config import RepoConfig, load_config

MARIMO = Path("data/marimo")
TASKS = Path("data/tasks_candidates.json")
OUT = Path("data/verified_tasks.json")
LOGS = Path("data/logs")
TIMEOUT = 900  # fallback seconds per pytest run
MAX_MEMORY_MB = int(os.environ.get("VERIFY_MAX_MEMORY_MB", "4096"))

# uv should use marimo's own environment, not this project's .venv
ENV = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}


def _make_memory_limiter(max_memory_mb: int = MAX_MEMORY_MB) -> Callable[[], None] | None:
    """Return a POSIX preexec_fn capping child heap memory via RLIMIT_DATA."""
    if os.name != "posix" or max_memory_mb <= 0:
        return None
    limit_bytes = max_memory_mb * 1024 * 1024

    def _apply_limit() -> None:
        try:
            import resource

            _soft, hard = resource.getrlimit(resource.RLIMIT_DATA)
            target = limit_bytes if hard == resource.RLIM_INFINITY else min(limit_bytes, hard)
            resource.setrlimit(resource.RLIMIT_DATA, (target, hard))
        except (ImportError, OSError, ValueError):
            pass

    return _apply_limit


def sh(cmd: list[str], cwd: Path = MARIMO, **kw: Any) -> subprocess.CompletedProcess[str]:
    if kw.get("timeout") is not None and "preexec_fn" not in kw:
        limiter = _make_memory_limiter()
        if limiter is not None:
            kw["preexec_fn"] = limiter
    return subprocess.run(cmd, check=False, cwd=cwd, env=ENV, capture_output=True, text=True, **kw)


def git(*args: str, cwd: Path = MARIMO) -> None:
    p = sh(["git", *args], cwd=cwd)
    if p.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {p.stderr.strip()[:300]}")


def parse_junit(path: Path | str) -> dict[str, str]:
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


def parse_junit_failures(
    path: Path | str,
    max_failures: int = 5,
    max_chars_per_failure: int = 1200,
) -> dict[str, str]:
    """Extract concise failure/error messages and tracebacks from a JUnit XML file."""
    failures: dict[str, str] = {}
    for tc in ET.parse(path).getroot().iter("testcase"):
        if len(failures) >= max_failures:
            break
        node = tc.find("failure")
        if node is None:
            node = tc.find("error")
        if node is None:
            continue
        tid = f'{tc.get("classname")}::{tc.get("name")}'
        msg = (node.get("message") or "").strip()
        body = (node.text or "").strip()
        detail = f"{msg}\n{body}".strip() if msg and body else (body or msg)
        if len(detail) > max_chars_per_failure:
            detail = detail[-max_chars_per_failure:]
        if detail:
            failures[tid] = detail
    return failures


def flips(before: dict[str, str], after: dict[str, str]) -> list[str]:
    """Tests that pass after the fix but did not pass before (failed, errored,
    skipped, or missing because the file could not be collected)."""
    return sorted(k for k, v in after.items() if v == "pass" and before.get(k) != "pass")


def _normalize_uv_groups(groups: list[str]) -> list[str]:
    """Ensure bare group names (e.g. 'test') are prefixed with '--group'."""
    normalized: list[str] = []
    expect_value = False
    for item in groups:
        if expect_value:
            normalized.append(item)
            expect_value = False
        elif item == "--group":
            normalized.append(item)
            expect_value = True
        elif item.startswith("-"):
            normalized.append(item)
        else:
            normalized.extend(["--group", item])
    return normalized


def run_tests(
    test_files: list[str],
    groups: list[str],
    log_path: Path | str | None = None,
    config: RepoConfig | None = None,
    cwd: Path = MARIMO,
    failure_details_out: dict[str, str] | None = None,
) -> tuple[dict[str, str] | None, str | None]:
    """Return (results dict or None, error string or None)."""
    if config is None:
        config = load_config()

    timeout = config.test_runner.timeout if config else TIMEOUT
    python_version = config.test_runner.python_version if config else "3.13"
    test_command = config.test_runner.command if config else "pytest"

    with tempfile.TemporaryDirectory() as d:
        xml = Path(d) / "result.xml"
        norm_groups = _normalize_uv_groups(groups)
        sync_deps = bool(getattr(config.test_runner, "sync_deps", False)) if config else False
        if not sync_deps and not norm_groups and (cwd / ".venv").is_dir():
            uv_flags: list[str] = ["--no-sync"]
        else:
            uv_flags = ["--python", python_version]
        cmd = [
            "uv", "run",
            *uv_flags,
            *norm_groups,
            test_command,
            *test_files,
            "-q", "-p", "no:sugar", "-p", "no:cacheprovider",
            f"--junitxml={xml}",
        ]
        try:
            p = sh(cmd, cwd=cwd, timeout=timeout)
        except subprocess.TimeoutExpired:
            if log_path:
                Path(log_path).write_text("TIMEOUT\n", encoding="utf-8")
            return None, "timeout"
        if log_path:
            out = (p.stdout or "") + (("\n" + p.stderr) if p.stderr else "")
            Path(log_path).write_text(out, encoding="utf-8")
        if not xml.exists():
            return None, "no junit output: " + (p.stderr or p.stdout)[-300:]
        if failure_details_out is not None:
            failure_details_out.update(parse_junit_failures(xml))
        return parse_junit(xml), None


def count(results: dict[str, str], status: str) -> int:
    return sum(1 for v in results.values() if v == status)


def _load_verified_tasks(out_file: Path) -> dict[int, dict[str, Any]]:
    """Load existing verification records safely, tolerating empty/corrupt JSON."""
    if not out_file.is_file():
        return {}
    try:
        raw = out_file.read_text(encoding="utf-8").strip()
        if not raw:
            return {}
        items = json.loads(raw)
        if not isinstance(items, list):
            return {}
        return {int(r["pr"]): r for r in items if isinstance(r, dict) and "pr" in r}
    except (OSError, ValueError, TypeError):
        return {}


def _save_verified_tasks(out_file: Path, records: list[dict[str, Any]]) -> None:
    """Atomically persist verification records to out_file via temp-file replace."""
    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = out_file.with_suffix(".tmp")
    tmp_file.write_text(json.dumps(records, indent=1), encoding="utf-8")
    os.replace(tmp_file, out_file)


def verify(
    t: dict[str, Any],
    groups: list[str],
    config: RepoConfig | None = None,
    repo_dir: Path = MARIMO,
    logs_dir: Path = LOGS,
) -> dict[str, Any]:
    # safety: destructive git commands must only run in the sandboxed clone, never root repo
    assert repo_dir.resolve() != Path.cwd().resolve(), "Destructive git operations must not run in the root repository"
    assert (repo_dir / ".git").exists(), f"{repo_dir} is not a git clone"

    rec: dict[str, Any] = {
        "pr": t["pr"],
        "issue": t["issue"],
        "verdict": None,
        "groups": [g for g in groups if g != "--group"],
    }
    merge = t["merge_commit_sha"]
    logs_dir.mkdir(parents=True, exist_ok=True)
    before_log = logs_dir / f"{t['pr']}_before.txt"
    after_log = logs_dir / f"{t['pr']}_after.txt"

    try:
        git("reset", "--hard", "-q", cwd=repo_dir)
        git("checkout", "-q", "--force", f"{merge}^1", cwd=repo_dir)
        git("checkout", merge, "--", *t["test_files"], cwd=repo_dir)
    except RuntimeError as e:
        rec.update(verdict="git_error", detail=str(e))
        return rec
    before, err = run_tests(t["test_files"], groups, log_path=before_log, config=config, cwd=repo_dir)
    if err or before is None:
        rec.update(verdict="run_error_before", detail=err or "no test results parsed")
        return rec
    try:
        git("reset", "--hard", "-q", cwd=repo_dir)
        git("checkout", "-q", "--force", merge, cwd=repo_dir)
    except RuntimeError as e:
        rec.update(verdict="git_error", detail=str(e))
        return rec
    after, err = run_tests(t["test_files"], groups, log_path=after_log, config=config, cwd=repo_dir)
    if err or after is None:
        rec.update(verdict="run_error_after", detail=err or "no test results parsed")
        return rec

    f2p = flips(before, after)
    still_failing = sorted(k for k, v in after.items() if v == "fail")
    rec.update(
        fail_to_pass=f2p,
        still_failing_after=still_failing,
        n_tests_before=len(before),
        n_tests_after=len(after),
        skipped_before=count(before, "skip"),
        skipped_after=count(after, "skip"),
    )
    if not f2p:
        rec["verdict"] = "no_fail_to_pass"
    elif still_failing:
        rec["verdict"] = "partial"
    else:
        rec["verdict"] = "ok"
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify candidate tasks by detecting fail-to-pass test flips.")
    ap.add_argument(
        "--config",
        type=Path,
        default=Path("configs/marimo.toml"),
        help="Path to repository configuration TOML file",
    )
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--all", action="store_true", help="use every candidate task")
    ap.add_argument("--optional", action="store_true", help="also install optional test groups")
    ap.add_argument("--redo", action="store_true", help="re-run tasks whose verdict is not 'ok'")
    args = ap.parse_args()

    config = load_config(args.config)

    # Derive clone and artifact directories from config
    config_data_dir = Path(config.paths.data_dir)
    if (config_data_dir / ".git").exists():
        repo_dir = config_data_dir
        artifacts_dir = config_data_dir.parent if config_data_dir.parent.name == "data" else config_data_dir
    elif (config_data_dir / config.repository.repo / ".git").exists():
        repo_dir = config_data_dir / config.repository.repo
        artifacts_dir = config_data_dir
    else:
        repo_dir = MARIMO
        artifacts_dir = Path("data")

    # safety: git reset --hard must only ever run inside the clone, never root repository
    assert repo_dir.resolve() != Path.cwd().resolve(), "Destructive git operations must not run in the root repository"
    assert (repo_dir / ".git").exists(), f"{repo_dir} is not a git clone; run from the repo root"

    tasks_file = artifacts_dir / "tasks_candidates.json"
    out_file = artifacts_dir / "verified_tasks.json"
    logs_dir = artifacts_dir / "logs"
    if config.repository.repo != "marimo":
        repo_candidates = Path("data") / f"{config.repository.repo}_tasks_candidates.json"
        if (config_data_dir / "tasks_candidates.json").exists():
            tasks_file = config_data_dir / "tasks_candidates.json"
        elif repo_candidates.exists():
            tasks_file = repo_candidates
        out_file = Path("data") / f"{config.repository.repo}_verified_tasks.json"
        logs_dir = Path("data") / f"{config.repository.repo}_logs"

    groups: list[str] = []
    for g in config.test_runner.default_groups:
        groups.extend(["--group", g])
    if args.optional:
        for g in config.test_runner.optional_groups:
            groups.extend(["--group", g])

    tasks = json.loads(tasks_file.read_text(encoding="utf-8"))
    if not args.all:
        tasks = [t for t in tasks if t["title_is_fix"] and not t["mentions_fix_location"]]
    if args.limit:
        tasks = tasks[: args.limit]

    done = _load_verified_tasks(out_file)
    if args.redo:
        done = {pr: r for pr, r in done.items() if r.get("verdict") == "ok"}
    todo = [t for t in tasks if t["pr"] not in done]
    print(f"{len(tasks)} tasks selected, {len(done)} already verified, {len(todo)} to run")
    print("pytest groups:", " ".join(groups))

    try:
        for i, t in enumerate(todo, 1):
            rec = verify(t, groups, config=config, repo_dir=repo_dir, logs_dir=logs_dir)
            done[t["pr"]] = rec
            _save_verified_tasks(out_file, list(done.values()))
            print(f"[{i}/{len(todo)}] PR {t['pr']} -> {rec['verdict']}", flush=True)
    finally:
        try:
            git("reset", "--hard", "-q", cwd=repo_dir)
            git("checkout", "-q", config.repository.default_branch, cwd=repo_dir)
        except RuntimeError as e:
            print(f"could not return to {config.repository.default_branch}:", e)

    selected = {t["pr"] for t in tasks}
    print("\nverdicts for the selected tasks:")
    for v, n in Counter(r["verdict"] for r in done.values() if r["pr"] in selected).most_common():
        print(f"  {v:<20}{n}")


if __name__ == "__main__":
    main()
