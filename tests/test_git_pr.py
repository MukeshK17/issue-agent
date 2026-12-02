"""Unit tests for agent.git_pr automated git branching and PR submission."""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import patch

from agent.git_pr import build_branch_name, build_pr_payload, submit_patch_pr


def test_build_branch_name_and_payload() -> None:
    branch = build_branch_name(421, "Fix Crash When Input Is Empty!")
    assert branch == "fix/issue-421-fix-crash-when-input-is-empty"

    title, body = build_pr_payload(
        task={"issue_number": 421, "issue_title": "Fix crash when input is empty"},
        modified_files=["src/parser.py"],
        diagnosis="Added empty-string guard.",
        test_summary="2 passed in 0.1s",
    )
    assert title.startswith("fix: ")
    assert "Fixes #421." in body
    assert "`src/parser.py`" in body
    assert "Added empty-string guard." in body
    assert "2 passed in 0.1s" in body


def test_submit_patch_pr_blocks_sensitive_files_before_git(tmp_path: Path) -> None:
    calls: list[list[str]] = []

    def fake_runner(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    bad_diff = (
        "--- a/.github/workflows/ci.yml\n"
        "+++ b/.github/workflows/ci.yml\n"
        "@@ -1 +1 @@\n"
        "-a\n"
        "+b\n"
    )
    res = submit_patch_pr(
        repo_dir=tmp_path,
        task={"issue_number": 99, "issue_title": "Unsafe edit"},
        patch_diff=bad_diff,
        runner=fake_runner,
    )
    assert not res.success
    assert "blocked" in (res.error or "").lower()
    assert calls == []


def test_submit_patch_pr_dry_run_and_full_flow(tmp_path: Path) -> None:
    diff = (
        "--- a/src/app.py\n"
        "+++ b/src/app.py\n"
        "@@ -1 +1 @@\n"
        "-x = 1\n"
        "+x = 2\n"
    )
    task = {"issue_number": 77, "issue_title": "Update default constant"}

    dry = submit_patch_pr(repo_dir=tmp_path, task=task, patch_diff=diff, dry_run=True)
    assert dry.success
    assert dry.dry_run
    assert dry.committed_files == ["src/app.py"]
    assert dry.pr_url is None

    cmds: list[list[str]] = []

    def fake_runner(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        cmds.append(cmd)
        if cmd[:3] == ["gh", "pr", "create"]:
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout="https://github.com/org/repo/pull/501\n",
                stderr="",
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with patch("agent.git_pr.apply_diff", return_value=(True, None)):
        res = submit_patch_pr(
            repo_dir=tmp_path,
            task=task,
            patch_diff=diff,
            draft=True,
            runner=fake_runner,
        )

    assert res.success
    assert res.pr_url == "https://github.com/org/repo/pull/501"
    assert ["git", "add", "--", "src/app.py"] in cmds
    gh_cmd = next(c for c in cmds if c[0] == "gh")
    assert "--draft" in gh_cmd
