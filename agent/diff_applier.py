"""Unified diff parser and patch applier with fuzzy hunk fallback.

Parses standard git unified diffs and applies modifications atomically,
supporting offset adjustment when original line numbers drift.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

# Headers
DIFF_HEADER_OLD = re.compile(r"^---\s+(?:[a-z]/)?(.*)$")
DIFF_HEADER_NEW = re.compile(r"^\+\+\+\s+(?:[a-z]/)?(.*)$")
HUNK_HEADER = re.compile(
    r"^@@\s+-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s+@@.*$"
)


@dataclass
class Hunk:
    old_start: int
    old_length: int
    new_start: int
    new_length: int
    lines: list[str]


@dataclass
class FilePatch:
    old_path: str
    new_path: str
    hunks: list[Hunk]


def parse_unified_diff(diff_text: str) -> list[FilePatch]:
    """Parse raw unified diff text into structured FilePatch objects."""
    file_patches: list[FilePatch] = []
    lines = diff_text.splitlines()
    i = 0

    while i < len(lines):
        line = lines[i]
        old_match = DIFF_HEADER_OLD.match(line)
        if old_match and i + 1 < len(lines):
            new_match = DIFF_HEADER_NEW.match(lines[i + 1])
            if new_match:
                old_file = old_match.group(1).strip()
                new_file = new_match.group(1).strip()
                i += 2
                hunks: list[Hunk] = []

                while i < len(lines):
                    hunk_match = HUNK_HEADER.match(lines[i])
                    if not hunk_match:
                        # Reached next diff header or end
                        if DIFF_HEADER_OLD.match(lines[i]):
                            break
                        i += 1
                        continue

                    old_start = int(hunk_match.group(1))
                    old_len = (
                        int(hunk_match.group(2))
                        if hunk_match.group(2) is not None
                        else 1
                    )
                    new_start = int(hunk_match.group(3))
                    new_len = (
                        int(hunk_match.group(4))
                        if hunk_match.group(4) is not None
                        else 1
                    )
                    i += 1

                    hunk_lines: list[str] = []
                    while i < len(lines):
                        cur_line = lines[i]
                        if cur_line.startswith(
                            ("--- ", "+++ ", "@@ ")
                        ) or DIFF_HEADER_OLD.match(cur_line):
                            break
                        if cur_line.startswith(
                            ("\\ No newline at end of file",)
                        ):
                            i += 1
                            continue
                        hunk_lines.append(cur_line)
                        i += 1

                    hunks.append(
                        Hunk(
                            old_start=old_start,
                            old_length=old_len,
                            new_start=new_start,
                            new_length=new_len,
                            lines=hunk_lines,
                        )
                    )

                file_patches.append(
                    FilePatch(old_path=old_file, new_path=new_file, hunks=hunks)
                )
                continue
        i += 1

    return file_patches


def _match_pattern_at(
    original: list[str],
    pattern: list[str],
    start_idx: int,
    ignore_trailing_ws: bool = False,
) -> bool:
    """Check if pattern matches original starting at start_idx."""
    if start_idx < 0 or start_idx + len(pattern) > len(original):
        return False
    for j, p_line in enumerate(pattern):
        orig_line = original[start_idx + j]
        if ignore_trailing_ws:
            if orig_line.rstrip() != p_line.rstrip():
                return False
        elif orig_line != p_line:
            return False
    return True


def _find_best_match_idx(
    original: list[str],
    pattern: list[str],
    nominal_idx: int,
    allow_fuzzy: bool,
    fuzzy_window: int,
) -> int | None:
    """Locate the best matching index for pattern, with fuzzy and full-file fallback."""
    if _match_pattern_at(original, pattern, nominal_idx):
        return nominal_idx
    if not allow_fuzzy:
        return None

    for delta in range(1, fuzzy_window + 1):
        for candidate in (nominal_idx - delta, nominal_idx + delta):
            if _match_pattern_at(original, pattern, candidate):
                return candidate

    if pattern:
        max_start = len(original) - len(pattern)
        exact_matches = [
            idx for idx in range(max(0, max_start + 1)) if _match_pattern_at(original, pattern, idx)
        ]
        if exact_matches:
            return min(exact_matches, key=lambda idx: abs(idx - nominal_idx))

        ws_matches = [
            idx
            for idx in range(max(0, max_start + 1))
            if _match_pattern_at(original, pattern, idx, ignore_trailing_ws=True)
        ]
        if ws_matches:
            return min(ws_matches, key=lambda idx: abs(idx - nominal_idx))

    return None


def apply_hunks_to_lines(
    lines: list[str],
    hunks: list[Hunk],
    allow_fuzzy: bool = True,
    fuzzy_window: int = 5,
) -> tuple[bool, list[str], str | None]:
    """Apply a list of hunks to a list of original lines in memory."""
    current = list(lines)
    offset_shift = 0

    for hunk_idx, hunk in enumerate(hunks, 1):
        expected_old_lines: list[str] = []
        replacement_lines: list[str] = []

        for h_line in hunk.lines:
            if not h_line:
                # Blank context line
                expected_old_lines.append("")
                replacement_lines.append("")
                continue
            marker = h_line[0]
            content = h_line[1:]
            if marker == " ":
                expected_old_lines.append(content)
                replacement_lines.append(content)
            elif marker == "-":
                expected_old_lines.append(content)
            elif marker == "+":
                replacement_lines.append(content)

        # Base target index
        nominal_idx = (hunk.old_start - 1) + offset_shift
        applied_idx = _find_best_match_idx(
            original=current,
            pattern=expected_old_lines,
            nominal_idx=nominal_idx,
            allow_fuzzy=allow_fuzzy,
            fuzzy_window=fuzzy_window,
        )

        if applied_idx is None:
            return (
                False,
                current,
                f"Hunk #{hunk_idx} failed to match target context at line {hunk.old_start}",
            )

        # Apply replacement
        current = (
            current[:applied_idx]
            + replacement_lines
            + current[applied_idx + len(expected_old_lines) :]
        )
        offset_shift += len(replacement_lines) - len(expected_old_lines)

    return True, current, None


def apply_diff(
    repo_dir: Path,
    diff_text: str,
    allow_fuzzy: bool = True,
    fuzzy_window: int = 5,
) -> tuple[bool, str | None]:
    """Atomically apply a unified diff to repository files.

    Args:
        repo_dir: Root directory of target repository.
        diff_text: Unified diff formatted string.
        allow_fuzzy: Whether to search adjacent lines when nominal line numbers drift.
        fuzzy_window: Maximum line offset to scan during fuzzy matching.

    Returns:
        (True, None) on clean application.
        (False, error_message) on failure with all modifications rolled back.
    """
    if not diff_text.strip():
        return True, None

    file_patches = parse_unified_diff(diff_text)
    if not file_patches:
        return False, "Failed to parse any valid file patches from diff text."

    # Backup original state for rollback
    backups: dict[Path, str | None] = {}
    pending_writes: dict[Path, str | None] = {}

    for patch in file_patches:
        target_path_str = (
            patch.new_path if patch.new_path != "/dev/null" else patch.old_path
        )
        file_path = repo_dir / target_path_str

        # Record original state if not already recorded
        if file_path not in backups:
            if file_path.is_file():
                try:
                    backups[file_path] = file_path.read_text(encoding="utf-8")
                except UnicodeDecodeError as exc:
                    return (
                        False,
                        f"Cannot read existing file {target_path_str}: {exc}",
                    )
            else:
                backups[file_path] = None

        original_content = backups[file_path]
        orig_lines = (
            original_content.splitlines()
            if original_content is not None
            else []
        )

        # Check for full file deletion
        if patch.new_path == "/dev/null":
            pending_writes[file_path] = None
            continue

        # Apply hunks in memory
        success, updated_lines, err = apply_hunks_to_lines(
            lines=orig_lines,
            hunks=patch.hunks,
            allow_fuzzy=allow_fuzzy,
            fuzzy_window=fuzzy_window,
        )

        if not success:
            return False, f"Error applying diff to {target_path_str}: {err}"

        new_content = "\n".join(updated_lines) + (
            "\n" if orig_lines or updated_lines else ""
        )
        pending_writes[file_path] = new_content

    # All files succeeded in memory -> commit to disk
    try:
        for file_path, content in pending_writes.items():
            if content is None:
                if file_path.exists():
                    file_path.unlink()
            else:
                file_path.parent.mkdir(parents=True, exist_ok=True)
                file_path.write_text(content, encoding="utf-8")
    except OSError as exc:
        # Rollback on disk write error
        for file_path, orig_content in backups.items():
            if orig_content is None:
                if file_path.exists():
                    file_path.unlink()
            else:
                file_path.write_text(orig_content, encoding="utf-8")
        return False, f"Failed writing patched files to disk: {exc}"

    return True, None
