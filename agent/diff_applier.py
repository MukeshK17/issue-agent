"""Unified diff parser and patch applier with fuzzy hunk fallback.

Parses standard git unified diffs and applies modifications atomically,
supporting offset adjustment when original line numbers drift.
"""

from __future__ import annotations

import difflib
import os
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


@dataclass
class SearchReplaceEdit:
    """A single SEARCH/REPLACE edit block targeting a repository file."""

    path: str
    search: str
    replace: str


FENCE_BLOCK_RE = re.compile(
    r"```(?:edit|patch|python|diff)?(?:[: \t]+([^\n`]+))?[ \t]*\r?\n([\s\S]*?)```",
    re.MULTILINE,
)
INNER_SEARCH_REPLACE_RE = re.compile(
    r"<<<<<<< SEARCH[ \t]*\r?\n([\s\S]*?)=======[ \t]*\r?\n([\s\S]*?)>>>>>>> REPLACE",
    re.MULTILINE,
)
RAW_SEARCH_REPLACE_BLOCK = re.compile(
    r"^([^\s`<>][^\n]*?)[ \t]*\r?\n<<<<<<< SEARCH[ \t]*\r?\n([\s\S]*?)=======[ \t]*\r?\n([\s\S]*?)>>>>>>> REPLACE",
    re.MULTILINE,
)
PRECEDING_PATH_RE = re.compile(
    r"(?:^|\n)(?:#{1,6}\s*|File:\s*|\*\*)?`?([A-Za-z0-9_./-]+\.[A-Za-z0-9]+)`?\*{0,2}:?[ \t]*\r?\n\s*$"
)


LINE_NUM_PREFIX = re.compile(r"^\s*\d+\s*\|\s?(.*)$")


def _strip_line_number_prefixes(lines: list[str]) -> list[str]:
    """Strip accidental `  12 | ` line-number prefixes copied from snippets."""
    non_empty = [line for line in lines if line.strip()]
    if not non_empty:
        return lines
    if all(LINE_NUM_PREFIX.match(line) for line in non_empty):
        return [
            m.group(1) if (m := LINE_NUM_PREFIX.match(line)) is not None else line
            for line in lines
        ]
    return lines


def _find_unique_nonempty_span(
    original: list[str],
    pattern: list[str],
) -> tuple[int, int] | None:
    """Locate a unique span in original matching pattern's non-empty stripped lines."""
    pat_nonempty = [line.strip() for line in pattern if line.strip()]
    if len(pat_nonempty) < 2:
        return None

    nonempty_indices = [idx for idx, line in enumerate(original) if line.strip()]
    if len(nonempty_indices) < len(pat_nonempty):
        return None

    matches: list[tuple[int, int]] = []
    for pos in range(len(nonempty_indices) - len(pat_nonempty) + 1):
        span_indices = nonempty_indices[pos : pos + len(pat_nonempty)]
        if all(
            original[orig_idx].strip() == pat_line
            for orig_idx, pat_line in zip(span_indices, pat_nonempty, strict=True)
        ):
            matches.append((span_indices[0], span_indices[-1] + 1))

    if len(matches) == 1:
        return matches[0]
    return None


def _closest_match_hint(original: list[str], pattern: list[str]) -> str:
    """Return a concise hint pointing to the closest matching line in original."""
    pat_nonempty = [line.strip() for line in pattern if line.strip()]
    if not pat_nonempty or not original:
        return ""

    win = min(len(original), max(len(pattern), len(pat_nonempty)))
    best_ratio = 0.0
    best_line = 0
    for start in range(len(original) - win + 1):
        window = [line.strip() for line in original[start : start + win] if line.strip()]
        if not window:
            continue
        ratio = difflib.SequenceMatcher(None, pat_nonempty, window).ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            best_line = start + 1

    if best_ratio >= 0.45 and best_line > 0:
        return f" (closest match near line {best_line})"
    return ""


def _suggest_repo_paths(repo_dir: Path, rel_path: str, limit: int = 5) -> list[str]:
    """Find candidate repository paths matching the missing file's basename or stem."""
    target_name = Path(rel_path).name.lower()
    target_stem = Path(rel_path).stem.lower()
    exact_name: list[str] = []
    stem_match: list[str] = []
    skip_dirs = {".git", ".venv", "__pycache__", "node_modules", ".mypy_cache", ".pytest_cache"}

    for root, dirs, files in os.walk(repo_dir):
        dirs[:] = [d for d in dirs if d not in skip_dirs]
        for fname in files:
            low = fname.lower()
            rel = str((Path(root) / fname).relative_to(repo_dir)).replace("\\", "/")
            if low == target_name:
                exact_name.append(rel)
            elif target_stem and target_stem in low and fname.endswith(".py"):
                stem_match.append(rel)
    return (exact_name + stem_match)[:limit]


def _clean_edit_path(raw_path: str) -> str:
    cleaned = raw_path.strip().strip("`\"'")
    if cleaned.startswith(("a/", "b/")):
        cleaned = cleaned[2:]
    return cleaned


def _normalize_block_body(raw_body: str) -> str:
    return raw_body.removesuffix("\n")


def parse_search_replace_blocks(text: str) -> list[SearchReplaceEdit]:
    """Parse one or more SEARCH/REPLACE edit blocks from model output."""
    edits: list[SearchReplaceEdit] = []
    consumed_spans: list[tuple[int, int]] = []

    for match in FENCE_BLOCK_RE.finditer(text):
        header_path, body = match.groups()
        inner_matches = list(INNER_SEARCH_REPLACE_RE.finditer(body))
        if not inner_matches:
            continue

        raw_path = (header_path or "").strip()
        if not raw_path:
            prefix = body[: inner_matches[0].start()].strip()
            if prefix and "\n" not in prefix and not prefix.startswith(("<<<<<<<", "=======", ">>>>>>>")):
                raw_path = prefix
        if not raw_path:
            preceding = text[: match.start()]
            if (pm := PRECEDING_PATH_RE.search(preceding)) is not None:
                raw_path = pm.group(1)

        path = _clean_edit_path(raw_path)
        if not path:
            continue

        for inner in inner_matches:
            search_text = _normalize_block_body(inner.group(1))
            replace_text = _normalize_block_body(inner.group(2))
            edits.append(SearchReplaceEdit(path=path, search=search_text, replace=replace_text))
        consumed_spans.append(match.span())

    for match in RAW_SEARCH_REPLACE_BLOCK.finditer(text):
        start, end = match.span()
        if any(s <= start and end <= e for s, e in consumed_spans):
            continue
        raw_path, search_text, replace_text = match.groups()
        path = _clean_edit_path(raw_path)
        if path:
            edits.append(
                SearchReplaceEdit(
                    path=path,
                    search=_normalize_block_body(search_text),
                    replace=_normalize_block_body(replace_text),
                )
            )

    return edits


def search_replace_to_unified_diff(
    repo_dir: Path,
    edits: list[SearchReplaceEdit],
    allow_fuzzy: bool = True,
    fuzzy_window: int = 5,
) -> tuple[bool, str | None, str | None]:
    """Convert SEARCH/REPLACE edits against files in repo_dir into a unified diff."""
    if not edits:
        return False, None, "No SEARCH/REPLACE edit blocks provided."

    grouped: dict[str, list[SearchReplaceEdit]] = {}
    for edit in edits:
        grouped.setdefault(edit.path, []).append(edit)

    diff_chunks: list[str] = []
    for rel_path, file_edits in grouped.items():
        file_path = repo_dir / rel_path
        if file_path.is_file():
            try:
                orig_text = file_path.read_text(encoding="utf-8")
            except UnicodeDecodeError as exc:
                return False, None, f"Cannot read existing file {rel_path}: {exc}"
            orig_lines = orig_text.splitlines()
            from_name = f"a/{rel_path}"
        else:
            orig_lines = []
            from_name = "/dev/null"

        updated_lines = list(orig_lines)
        for edit_idx, edit in enumerate(file_edits, 1):
            search_lines = _strip_line_number_prefixes(
                edit.search.splitlines() if edit.search != "" else []
            )
            replace_lines = _strip_line_number_prefixes(
                edit.replace.splitlines() if edit.replace != "" else []
            )

            if not search_lines:
                if not updated_lines:
                    updated_lines = replace_lines
                    continue
                return (
                    False,
                    None,
                    f"SEARCH block #{edit_idx} for {rel_path} is empty on a non-empty file.",
                )

            if not file_path.is_file() and edit_idx == 1 and not updated_lines:
                suggestions = _suggest_repo_paths(repo_dir, rel_path)
                hint = f" Did you mean: {', '.join(suggestions)}?" if suggestions else ""
                return (
                    False,
                    None,
                    f"Target file '{rel_path}' does not exist in repository.{hint}",
                )

            if search_lines == replace_lines:
                return (
                    False,
                    None,
                    f"SEARCH/REPLACE block #{edit_idx} for {rel_path} produced no changes (SEARCH and REPLACE are identical).",
                )

            match_idx = _find_best_match_idx(
                original=updated_lines,
                pattern=search_lines,
                nominal_idx=0,
                allow_fuzzy=allow_fuzzy,
                fuzzy_window=fuzzy_window,
            )
            if match_idx is not None:
                match_end = match_idx + len(search_lines)
            else:
                trimmed_s = list(search_lines)
                trimmed_r = list(replace_lines)
                while trimmed_s and trimmed_r and not trimmed_s[0].strip() and not trimmed_r[0].strip():
                    trimmed_s.pop(0)
                    trimmed_r.pop(0)
                while trimmed_s and trimmed_r and not trimmed_s[-1].strip() and not trimmed_r[-1].strip():
                    trimmed_s.pop()
                    trimmed_r.pop()

                matched_trimmed = False
                if trimmed_s and trimmed_s != search_lines:
                    t_idx = _find_best_match_idx(
                        original=updated_lines,
                        pattern=trimmed_s,
                        nominal_idx=0,
                        allow_fuzzy=allow_fuzzy,
                        fuzzy_window=fuzzy_window,
                    )
                    if t_idx is not None:
                        match_idx = t_idx
                        match_end = t_idx + len(trimmed_s)
                        replace_lines = trimmed_r
                        matched_trimmed = True

                if not matched_trimmed:
                    span_pattern = trimmed_s if trimmed_s else search_lines
                    if allow_fuzzy and (
                        span := _find_unique_nonempty_span(updated_lines, span_pattern)
                    ) is not None:
                        match_idx, match_end = span
                        if trimmed_s:
                            replace_lines = trimmed_r
                    else:
                        hint = _closest_match_hint(updated_lines, search_lines)
                        return (
                            False,
                            None,
                            f"SEARCH block #{edit_idx} did not match any lines in {rel_path}.{hint}",
                        )
            updated_lines = (
                updated_lines[:match_idx]
                + replace_lines
                + updated_lines[match_end:]
            )

        udiff = list(
            difflib.unified_diff(
                orig_lines,
                updated_lines,
                fromfile=from_name,
                tofile=f"b/{rel_path}",
                lineterm="",
            )
        )
        if udiff:
            diff_chunks.append("\n".join(udiff))

    if not diff_chunks:
        return False, None, f"SEARCH/REPLACE edits produced no changes in {', '.join(grouped.keys())}."

    return True, "\n".join(diff_chunks) + "\n", None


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
    ignore_all_indent: bool = False,
) -> bool:
    """Check if pattern matches original starting at start_idx."""
    if start_idx < 0 or start_idx + len(pattern) > len(original):
        return False
    for j, p_line in enumerate(pattern):
        orig_line = original[start_idx + j]
        if ignore_all_indent:
            if orig_line.strip() != p_line.strip():
                return False
        elif ignore_trailing_ws:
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

        if len(pattern) >= 2 or (len(pattern) == 1 and len(pattern[0].strip()) >= 12):
            strip_matches = [
                idx
                for idx in range(max(0, max_start + 1))
                if _match_pattern_at(original, pattern, idx, ignore_all_indent=True)
            ]
            if len(strip_matches) == 1:
                return strip_matches[0]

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
        edits = parse_search_replace_blocks(diff_text)
        if edits:
            ok, converted_diff, conv_err = search_replace_to_unified_diff(
                repo_dir=repo_dir,
                edits=edits,
                allow_fuzzy=allow_fuzzy,
                fuzzy_window=fuzzy_window,
            )
            if not ok or not converted_diff:
                return False, conv_err
            file_patches = parse_unified_diff(converted_diff)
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
