"""Git-native unified diff validator and patch applicator.

Extracts unified diffs from LLM completions, validates repository-boundary paths
and patches via `git apply --check`, applies them with `git apply`, reports rejected
hunks, and falls back to pure-Python fuzzy hunk matching when line numbers drift.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from agent.diff_applier import (
    HUNK_HEADER,
    FilePatch,
    apply_diff,
    parse_unified_diff,
)
from agent.react_loop import extract_diff_patch

DIFF_START_REGEX = re.compile(r"^(?:diff --git |---\s+)")
HEADER_LINE_REGEX = re.compile(
    r"^(?:diff --git |index |new file mode |deleted file mode |old mode |new mode |---\s+|\+\+\+\s+)"
)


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


def _trim_raw_diff(text: str) -> str:
    """Bound raw (non-fenced) diff extraction before any trailing prose."""
    lines = text.splitlines()
    start_idx: int | None = None
    for idx, line in enumerate(lines):
        if DIFF_START_REGEX.match(line):
            start_idx = idx
            break
    if start_idx is None:
        return text

    kept: list[str] = []
    old_rem = 0
    new_rem = 0
    in_hunk = False

    for line in lines[start_idx:]:
        if in_hunk:
            if line.startswith((" ", "-", "+")):
                kept.append(line)
                if line[0] in (" ", "-"):
                    old_rem = max(0, old_rem - 1)
                if line[0] in (" ", "+"):
                    new_rem = max(0, new_rem - 1)
                if old_rem == 0 and new_rem == 0:
                    in_hunk = False
                continue
            if line.startswith("\\ No newline"):
                kept.append(line)
                continue
            if line == "" and (old_rem > 0 or new_rem > 0):
                kept.append(line)
                old_rem = max(0, old_rem - 1)
                new_rem = max(0, new_rem - 1)
                if old_rem == 0 and new_rem == 0:
                    in_hunk = False
                continue
            # Hunk ended unexpectedly or prose started
            in_hunk = False

        hunk_match = HUNK_HEADER.match(line)
        if hunk_match:
            old_rem = int(hunk_match.group(2)) if hunk_match.group(2) is not None else 1
            new_rem = int(hunk_match.group(4)) if hunk_match.group(4) is not None else 1
            in_hunk = old_rem > 0 or new_rem > 0
            kept.append(line)
            continue

        if HEADER_LINE_REGEX.match(line) or line.startswith("\\ No newline"):
            kept.append(line)
            continue

        if line == "":
            # Allow blank separator lines between file patches only if followed by diff lines
            continue

        # Any non-diff prose after headers/hunks stops extraction
        break

    return "\n".join(kept)


def normalize_diff(diff_text: str) -> str:
    """Ensure extracted LLM diff text has clean git headers and trailing newline."""
    fenced_match = re.search(
        r"```(?:diff|patch)?\s*\n(--- [^\n]+\n\+\+\+ [^\n]+[\s\S]*?)\n```",
        diff_text,
        re.IGNORECASE,
    )
    if fenced_match:
        cleaned = fenced_match.group(1).strip()
    else:
        raw = extract_diff_patch(diff_text) or diff_text
        cleaned = _trim_raw_diff(raw).strip()

    if not cleaned:
        return ""
    if not cleaned.endswith("\n"):
        cleaned += "\n"
    return cleaned


def _validate_repo_paths(repo_path: Path, patches: list[FilePatch]) -> str | None:
    """Ensure all patch paths stay strictly within repo_path without symlink escapes."""
    resolved_root = repo_path.resolve()
    for patch in patches:
        for rel in (patch.old_path, patch.new_path):
            if not rel or rel == "/dev/null":
                continue
            rel_path = Path(rel)
            if rel_path.is_absolute() or ".." in rel_path.parts:
                return f"Unsafe patch path outside repository boundary: {rel}"

            # Check existing ancestors and target for symlink escapes
            cur = repo_path
            for part in rel_path.parts:
                cur = cur / part
                if cur.is_symlink():
                    return f"Unsafe symlinked path in patch: {rel}"
            try:
                resolved_target = (repo_path / rel_path).resolve()
                resolved_target.relative_to(resolved_root)
            except ValueError:
                return f"Patch path resolves outside repository root: {rel}"

            target_path = repo_path / rel_path
            if target_path.is_file() and target_path.stat().st_nlink > 1:
                return f"Unsafe hard-linked path in patch (nlink={target_path.stat().st_nlink}): {rel}"
    return None


def _validate_patches_structure(patches: list[FilePatch]) -> str | None:
    """Reject zero-hunk patches, zero-length hunks, and incomplete hunk line counts."""
    for patch in patches:
        target = patch.new_path if patch.new_path != "/dev/null" else patch.old_path
        if not patch.hunks:
            return f"Patch for '{target}' has headers but contains zero hunks."
        for hunk in patch.hunks:
            if hunk.old_length == 0 and hunk.new_length == 0:
                return f"Patch for '{target}' contains malformed zero-length hunk."
            old_count = 0
            new_count = 0
            for h_line in hunk.lines:
                if h_line.startswith("\\ No newline"):
                    continue
                if h_line == "" or h_line[0] == " ":
                    old_count += 1
                    new_count += 1
                elif h_line[0] == "-":
                    old_count += 1
                elif h_line[0] == "+":
                    new_count += 1
            if old_count != hunk.old_length or new_count != hunk.new_length:
                return (
                    f"Malformed hunk in '{target}': declared (-{hunk.old_length}, +{hunk.new_length}) "
                    f"but found (-{old_count}, +{new_count})."
                )
    return None


def _validate_deletions_for_fuzzy(repo_path: Path, patches: list[FilePatch]) -> str | None:
    """Verify deletion hunks match existing file content before allowing fuzzy fallback."""
    for patch in patches:
        if patch.new_path != "/dev/null":
            continue
        target = repo_path / patch.old_path
        if not target.is_file():
            return f"Cannot delete missing file in fuzzy fallback: {patch.old_path}"

        try:
            actual_lines = target.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError as exc:
            return f"Cannot read file for deletion validation {patch.old_path}: {exc}"

        expected_old: list[str] = []
        for hunk in patch.hunks:
            if hunk.new_length != 0:
                return (
                    f"Deletion hunk for '{patch.old_path}' has non-zero new length "
                    f"({hunk.new_length}); refusing fuzzy deletion."
                )
            hunk_old: list[str] = []
            for h_line in hunk.lines:
                if h_line.startswith("\\ No newline"):
                    continue
                if not h_line or h_line[0] != "-":
                    return (
                        f"Deletion hunk for '{patch.old_path}' contains non-deletion line; "
                        "refusing fuzzy deletion."
                    )
                hunk_old.append(h_line[1:])
            if len(hunk_old) != hunk.old_length:
                return (
                    f"Deletion hunk line count ({len(hunk_old)}) does not match header "
                    f"old_length ({hunk.old_length}) for '{patch.old_path}'."
                )
            expected_old.extend(hunk_old)

        if actual_lines != expected_old:
            return (
                f"Deletion hunk content does not match existing file '{patch.old_path}'; "
                "refusing fuzzy deletion."
            )
    return None


def _try_fuzzy_fallback(
    repo_path: Path,
    normalized: str,
    patches: list[FilePatch],
    files: list[str],
    primary_error: str,
) -> PatchApplyResult:
    path_err = _validate_repo_paths(repo_path, patches)
    if path_err:
        return PatchApplyResult(
            success=False,
            applied_via="none",
            modified_files=files,
            error=f"{primary_error}; {path_err}",
        )

    del_err = _validate_deletions_for_fuzzy(repo_path, patches)
    if del_err:
        return PatchApplyResult(
            success=False,
            applied_via="none",
            modified_files=files,
            error=f"{primary_error}; {del_err}",
        )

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
        error=f"{primary_error}; fuzzy applier failed: {fuzzy_err}",
    )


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

    patches = parse_unified_diff(normalized)
    files = extract_modified_files(normalized)
    if not patches or not files:
        return PatchApplyResult(
            success=False,
            applied_via="none",
            error="Diff is missing valid file headers (`---` / `+++`).",
        )

    struct_err = _validate_patches_structure(patches)
    if struct_err:
        return PatchApplyResult(
            success=False,
            applied_via="none",
            modified_files=files,
            error=struct_err,
        )

    path_err = _validate_repo_paths(repo_path, patches)
    if path_err:
        return PatchApplyResult(
            success=False,
            applied_via="none",
            modified_files=files,
            error=path_err,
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

    patches = parse_unified_diff(normalized)
    files = extract_modified_files(normalized)
    if not patches or not files:
        return PatchApplyResult(
            success=False,
            applied_via="none",
            error="Diff is missing valid file headers (`---` / `+++`).",
        )

    struct_err = _validate_patches_structure(patches)
    if struct_err:
        return PatchApplyResult(
            success=False,
            applied_via="none",
            modified_files=files,
            error=struct_err,
        )

    if not repo_path.is_dir():
        return PatchApplyResult(
            success=False,
            applied_via="none",
            modified_files=files,
            error=f"Repository directory does not exist: {repo_path}",
        )

    path_err = _validate_repo_paths(repo_path, patches)
    if path_err:
        return PatchApplyResult(
            success=False,
            applied_via="none",
            modified_files=files,
            error=path_err,
        )

    if check_first:
        check_res = check_patch(repo_path, normalized)
        if not check_res.success:
            if fallback_fuzzy:
                return _try_fuzzy_fallback(
                    repo_path,
                    normalized,
                    patches,
                    files,
                    f"git apply check failed ({check_res.error})",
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
        return _try_fuzzy_fallback(repo_path, normalized, patches, files, err_msg)

    return PatchApplyResult(
        success=False,
        applied_via="none",
        modified_files=files,
        error=err_msg,
    )
