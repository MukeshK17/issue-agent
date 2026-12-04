"""Hermetic unit tests for cli.solve_issue live resolution runner."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from agent.eval_patch import EvalPatchResult
from agent.llm import MockLLMProvider
from cli.solve_issue import main, solve_live_issue


def test_solve_live_issue_zero_shot_dry_run(tmp_path: Path) -> None:
    (tmp_path / "math_utils.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")

    fake_task = {
        "id": "org/repo#10",
        "issue_number": 10,
        "issue_title": "Fix add bug",
        "issue_body": "add subtracts instead of adding",
    }
    diff = (
        "--- a/math_utils.py\n"
        "+++ b/math_utils.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def add(a, b):\n"
        "-    return a - b\n"
        "+    return a + b\n"
    )
    llm = MockLLMProvider(default_response=f"```diff\n{diff}```")

    outcome = solve_live_issue(
        issue_spec="org/repo#10",
        repo_dir=tmp_path,
        strategy="zero_shot",
        dry_run=True,
        llm=llm,
        fetch_fn=lambda *_a, **_kw: fake_task,
    )
    assert outcome.success
    assert outcome.pr_result is not None
    assert outcome.pr_result.dry_run
    assert outcome.pr_result.committed_files == ["math_utils.py"]


def test_solve_live_issue_blocks_unsafe_path_and_budget_exceeded(tmp_path: Path) -> None:
    fake_task = {"id": "org/repo#11", "issue_number": 11, "issue_title": "Edit CI", "issue_body": "body"}
    unsafe_diff = "--- a/.github/workflows/ci.yml\n+++ b/.github/workflows/ci.yml\n@@ -1 +1 @@\n-a\n+b\n"
    llm = MockLLMProvider(default_response=f"```diff\n{unsafe_diff}```")

    blocked = solve_live_issue(
        issue_spec="org/repo#11",
        repo_dir=tmp_path,
        strategy="react",
        dry_run=True,
        llm=llm,
        fetch_fn=lambda *_a, **_kw: fake_task,
    )
    assert not blocked.success
    assert "blocked" in (blocked.error or "").lower()

    # Budget exceeded
    over_budget = solve_live_issue(
        issue_spec="org/repo#11",
        repo_dir=tmp_path,
        strategy="zero_shot",
        max_cost_usd=0.0,
        llm=MockLLMProvider(
            default_response="```diff\n--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-1\n+2\n```",
            model="gpt-4o-mini",
        ),
        fetch_fn=lambda *_a, **_kw: fake_task,
    )
    assert not over_budget.success
    assert "budget exceeded" in (over_budget.error or "").lower()


def test_solve_live_issue_repair_and_cli_main(tmp_path: Path) -> None:
    fake_task = {"id": "org/repo#12", "issue_number": 12, "issue_title": "Fix bug", "issue_body": "desc"}
    good_diff = "--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-1\n+2\n"
    llm = MockLLMProvider(default_response=f"```diff\n{good_diff}```")

    outcome = solve_live_issue(
        issue_spec="org/repo#12",
        repo_dir=tmp_path,
        strategy="repair",
        dry_run=True,
        llm=llm,
        fetch_fn=lambda *_a, **_kw: fake_task,
        eval_fn=lambda *_a, **_kw: EvalPatchResult(applied=True, resolved=True),
    )
    assert outcome.success

    with pytest.raises(ValueError, match="Unsupported strategy"):
        solve_live_issue("org/repo#12", strategy="unknown", fetch_fn=lambda *_a, **_kw: fake_task)

    with (
        patch("sys.argv", ["solve_issue.py", "--issue", "org/repo#12", "--repo-dir", str(tmp_path), "--dry-run"]),
        patch("cli.solve_issue.fetch_live_issue", return_value=fake_task),
    ):
        rc = main()
    assert rc == 1  # MockLLMProvider default text has no diff


def test_solve_live_issue_dry_run_rejects_unapplicable_patch(tmp_path: Path) -> None:
    (tmp_path / "math_utils.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    fake_task = {"id": "org/repo#13", "issue_number": 13, "issue_title": "Bug", "issue_body": "desc"}
    bad_diff = "--- a/math_utils.py\n+++ b/math_utils.py\n@@ -1,2 +1,2 @@\n-nonexistent_line\n+new_line\n"
    llm = MockLLMProvider(default_response=f"```diff\n{bad_diff}```")

    outcome = solve_live_issue(
        issue_spec="org/repo#13",
        repo_dir=tmp_path,
        strategy="zero_shot",
        dry_run=True,
        llm=llm,
        fetch_fn=lambda *_a, **_kw: fake_task,
    )
    assert not outcome.success
    assert "Dry-run patch check failed" in (outcome.error or "")
