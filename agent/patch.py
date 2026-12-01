"""Git-native unified diff validator and patch applicator.

Extracts unified diffs from LLM completions, validates patches via `git apply --check`,
applies them with `git apply`, reports rejected hunks, and falls back to pure-Python
fuzzy hunk matching when line numbers drift.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from agent.diff_applier import apply_diff, parse_unified_diff
from agent.react_loop import extract_diff_patch


@dataclass
class PatchApplyResult:
    """Outcome of validating or applying a unified diff patch."""

    success: bool
    applied_via: str  # "git_apply", "fuzzy_applier", "check_only", "none"
    modified_files: list[str] = field(default_factory=list)
    error: str | None = None


def extract_modified_files(diff_text: str) -> list[str]:
    """Return deduplicated repository-relative file paths touched by a unified diff."""
    patches = parse_unified_diff(diff_text)
    paths: list[str] = []
    seen: set[str] = set()
    for patch in patches:
        candidate = patch.new_path if patch.new_path != "/dev/null" else patch.old_path
        if candidate and candidate != "/dev/null" and candidate not in seen:
            seen.add(candidate)
            paths.append(candidate)
    return paths


def normalize_diff(diff_text: str) -> str:
    """Ensure extracted LLM diff text has clean git headers and trailing newline."""
    extracted = extract_diff_patch(diff_text) or diff_text
    cleaned = extracted.strip()
    if not cleaned:
        return ""
    if not cleaned.endswith("\n"):
        cleaned += "\n"
    return cleaned


def _run_git_apply(
    repo_dir: Path,
    diff_text: str,
    check_only: bool = False,
) -> subprocess.CompletedProcess[str]:
    cmd = ["git", "apply", "--whitespace=nowarn"]
    if check_only:
        cmd.append("--check")
    cmd.append("-")
    return subprocess.run(
        cmd,
        cwd=repo_dir,
        input=diff_text,
        capture_output=True,
        text=True,
        check=False,
    )


def check_patch(repo_dir: Path | str, diff_text: str) -> PatchApplyResult:
    """Validate a candidate patch using `git apply --check` without modifying files."""
    repo_path = Path(repo_dir)
    if not repo_path.is_dir():
        return PatchApplyResult(
            success=False,
            applied_via="none",
            error=f"Repository directory does not exist: {repo_path}",
        )

    normalized = normalize_diff(diff_text)
    if not normalized:
        return PatchApplyResult(
            success=False,
            applied_via="none",
            error="No valid unified diff content found.",
        )

    files = extract_modified_files(normalized)
    if not files:
        return PatchApplyResult(
            success=False,
            applied_via="none",
            error="Diff is missing valid file headers (`---` / `+++`).",
        )

    proc = _run_git_apply(repo_path, normalized, check_only=True)
    if proc.returncode == 0:
        return PatchApplyResult(
            success=True,
            applied_via="check_only",
            modified_files=files,
        )

    err_msg = proc.stderr.strip() or proc.stdout.strip() or "git apply --check failed."
    return PatchApplyResult(
        success=False,
        applied_via="none",
        modified_files=files,
        error=err_msg,
    )


def apply_patch(
    repo_dir: Path | str,
    diff_text: str,
    check_first: bool = True,
    fallback_fuzzy: bool = True,
) -> PatchApplyResult:
    """Validate and apply a unified diff patch to a repository checkout."""
    repo_path = Path(repo_dir)
    normalized = normalize_diff(diff_text)
    if not normalized:
        return PatchApplyResult(
            success=False,
            applied_via="none",
            error="No valid unified diff content found.",
        )

    files = extract_modified_files(normalized)
    if not files:
        return PatchApplyResult(
            success=False,
            applied_via="none",
            error="Diff is missing valid file headers (`---` / `+++`).",
        )

    if not repo_path.is_dir():
        return PatchApplyResult(
            success=False,
            applied_via="none",
            modified_files=files,
            error=f"Repository directory does not exist: {repo_path}",
        )

    if check_first:
        check_res = check_patch(repo_path, normalized)
        if not check_res.success:
            if fallback_fuzzy:
                ok, fuzzy_err = apply_diff(repo_path, normalized, allow_fuzzy=True)
                if ok:
                    return PatchApplyResult(
                        success=True,
                        applied_via="fuzzy_applier",
                        modified_files=files,
                    )
                return PatchApplyResult(
                    success=False,
                    applied_via="none",
                    modified_files=files,
                    error=f"git apply check failed ({check_res.error}); fuzzy applier failed ({fuzzy_err})",
                )
            return check_res

    proc = _run_git_apply(repo_path, normalized, check_only=False)
    if proc.returncode == 0:
        return PatchApplyResult(
            success=True,
            applied_via="git_apply",
            modified_files=files,
        )

    err_msg = proc.stderr.strip() or proc.stdout.strip() or "git apply failed."
    if fallback_fuzzy:
        ok, fuzzy_err = apply_diff(repo_path, normalized, allow_fuzzy=True)
        if ok:
            return PatchApplyResult(
                success=True,
                applied_via="fuzzy_applier",
                modified_files=files,
            )
        err_msg = f"{err_msg}; fuzzy applier failed: {fuzzy_err}"

    return PatchApplyResult(
        success=False,
        applied_via="none",
        modified_files=files,
        error=err_msg,
    )
