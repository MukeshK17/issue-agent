"""Automated git branching, explicit staging, commit, and draft PR submitter.

Validates candidate patches against SafetyPolicy before mutating git state,
stages touched files explicitly by path, and opens draft Pull Requests via `gh`.
"""

from __future__ import annotations

import re
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agent.diff_applier import apply_diff
from agent.safety import SafetyPolicy, validate_diff_safety


@dataclass
class GitPRResult:
    """Result of preparing or submitting an automated Pull Request."""

    success: bool
    branch: str
    pr_title: str = ""
    pr_body: str = ""
    pr_url: str | None = None
    committed_files: list[str] = field(default_factory=list)
    dry_run: bool = False
    error: str | None = None


def slugify_title(title: str, max_len: int = 40) -> str:
    """Convert an issue title into a safe lowercase git branch slug."""
    cleaned = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip("-")
    return cleaned


def build_branch_name(issue_number: int, issue_title: str) -> str:
    """Construct a branch name of the form `fix/issue-<number>-<slug>`."""
    slug = slugify_title(issue_title)
    return f"fix/issue-{issue_number}-{slug}" if slug else f"fix/issue-{issue_number}"


def build_pr_payload(
    task: dict[str, Any],
    modified_files: list[str],
    diagnosis: str = "",
    test_summary: str = "",
) -> tuple[str, str]:
    """Generate structured PR title and markdown body referencing the target issue."""
    issue_number = int(task.get("issue_number") or task.get("pr") or 0)
    issue_title = str(task.get("issue_title") or "Automated issue fix").strip()
    pr_title = f"fix: {issue_title}"
    if len(pr_title) > 72:
        pr_title = pr_title[:69].rstrip() + "..."

    sections: list[str] = []
    if issue_number > 0:
        sections.append(f"Fixes #{issue_number}.")

    if diagnosis.strip():
        sections.append(f"### Diagnosis\n{diagnosis.strip()}")

    if modified_files:
        file_lines = "\n".join(f"- `{f}`" for f in modified_files)
        sections.append(f"### Modified Files\n{file_lines}")

    if test_summary.strip():
        sections.append(f"### Verification Logs\n```\n{test_summary.strip()}\n```")

    sections.append(
        "---\n*Generated autonomously by `repo-issue-agent` (draft mode for maintainer review).*"
    )
    return pr_title, "\n\n".join(sections)


def _run_cmd(
    cmd: list[str],
    cwd: Path,
    runner: Callable[..., subprocess.CompletedProcess[str]],
) -> subprocess.CompletedProcess[str]:
    return runner(cmd, cwd=cwd, capture_output=True, text=True, check=False)


def submit_patch_pr(
    repo_dir: Path | str,
    task: dict[str, Any],
    patch_diff: str,
    base_branch: str = "main",
    remote: str = "origin",
    draft: bool = True,
    dry_run: bool = False,
    diagnosis: str = "",
    test_summary: str = "",
    policy: SafetyPolicy | None = None,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> GitPRResult:
    """Validate patch safety, branch, commit touched files, push, and open a PR."""
    issue_number = int(task.get("issue_number") or task.get("pr") or 0)
    issue_title = str(task.get("issue_title") or "issue-fix")
    branch = build_branch_name(issue_number, issue_title)

    # 1. Safety guardrail check before touching git or filesystem
    safety_res = validate_diff_safety(patch_diff, policy=policy)
    if not safety_res.allowed:
        return GitPRResult(
            success=False,
            branch=branch,
            error=safety_res.reason or "Patch failed SafetyPolicy validation.",
        )

    pr_title, pr_body = build_pr_payload(
        task=task,
        modified_files=safety_res.touched_files,
        diagnosis=diagnosis,
        test_summary=test_summary,
    )

    if dry_run:
        return GitPRResult(
            success=True,
            branch=branch,
            pr_title=pr_title,
            pr_body=pr_body,
            committed_files=safety_res.touched_files,
            dry_run=True,
        )

    repo_path = Path(repo_dir)
    if not repo_path.is_dir():
        return GitPRResult(
            success=False,
            branch=branch,
            pr_title=pr_title,
            pr_body=pr_body,
            error=f"Repository directory does not exist: {repo_path}",
        )

    # 2. Create feature branch off base_branch
    chk_base = _run_cmd(["git", "checkout", base_branch], repo_path, runner)
    if chk_base.returncode != 0:
        return GitPRResult(
            success=False,
            branch=branch,
            error=f"Failed to checkout base branch '{base_branch}': {chk_base.stderr.strip()}",
        )

    chk_branch = _run_cmd(["git", "checkout", "-b", branch], repo_path, runner)
    if chk_branch.returncode != 0:
        return GitPRResult(
            success=False,
            branch=branch,
            error=f"Failed to create branch '{branch}': {chk_branch.stderr.strip()}",
        )

    # 3. Apply validated patch
    applied, apply_err = apply_diff(repo_path, patch_diff, allow_fuzzy=True)
    if not applied:
        return GitPRResult(
            success=False,
            branch=branch,
            error=f"Failed to apply patch: {apply_err}",
        )

    # 4. Explicitly stage touched files (never bulk `git add .`)
    for rel_file in safety_res.touched_files:
        add_proc = _run_cmd(["git", "add", "--", rel_file], repo_path, runner)
        if add_proc.returncode != 0:
            return GitPRResult(
                success=False,
                branch=branch,
                error=f"Failed to stage '{rel_file}': {add_proc.stderr.strip()}",
            )

    commit_msg = f"fix: resolve #{issue_number} ({slugify_title(issue_title, max_len=30)})"
    commit_proc = _run_cmd(["git", "commit", "-m", commit_msg], repo_path, runner)
    if commit_proc.returncode != 0:
        return GitPRResult(
            success=False,
            branch=branch,
            error=f"Failed to commit changes: {commit_proc.stderr.strip()}",
        )

    # 5. Push branch and open PR
    push_proc = _run_cmd(["git", "push", "-u", remote, branch], repo_path, runner)
    if push_proc.returncode != 0:
        return GitPRResult(
            success=False,
            branch=branch,
            committed_files=safety_res.touched_files,
            error=f"Failed to push branch '{branch}': {push_proc.stderr.strip()}",
        )

    gh_cmd = [
        "gh",
        "pr",
        "create",
        "--title",
        pr_title,
        "--body",
        pr_body,
        "--base",
        base_branch,
        "--head",
        branch,
    ]
    if draft:
        gh_cmd.append("--draft")

    pr_proc = _run_cmd(gh_cmd, repo_path, runner)
    if pr_proc.returncode != 0:
        return GitPRResult(
            success=False,
            branch=branch,
            pr_title=pr_title,
            pr_body=pr_body,
            committed_files=safety_res.touched_files,
            error=f"Failed to create PR via gh: {pr_proc.stderr.strip()}",
        )

    pr_url = pr_proc.stdout.strip().splitlines()[-1].strip() if pr_proc.stdout.strip() else None
    return GitPRResult(
        success=True,
        branch=branch,
        pr_title=pr_title,
        pr_body=pr_body,
        pr_url=pr_url,
        committed_files=safety_res.touched_files,
    )
