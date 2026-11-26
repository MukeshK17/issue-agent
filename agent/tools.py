"""Read-only repository inspection tools for autonomous agents.

Provides sandboxed file reading, code searching, and directory listing tools
enforcing path isolation and repository boundaries.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

EXCLUDED_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    "node_modules",
}


class ToolSecurityError(PermissionError):
    """Raised when an agent attempts to access files outside the repository root."""


class RepoInspector:
    """Read-only filesystem inspector bounded within a repository directory."""

    def __init__(self, repo_root: Path | str = ".") -> None:
        self.repo_root = Path(repo_root).resolve()
        if not self.repo_root.is_dir():
            raise FileNotFoundError(f"Repository root does not exist: {self.repo_root}")

    def _resolve_safe(self, rel_path: str | Path) -> Path:
        """Resolve a path and assert it does not escape repo_root."""
        target = (self.repo_root / rel_path).resolve()
        try:
            target.relative_to(self.repo_root)
        except ValueError as err:
            raise ToolSecurityError(
                f"Access denied: path '{rel_path}' escapes repository root '{self.repo_root}'"
            ) from err
        return target

    def read_file(
        self,
        path: str | Path,
        start_line: int | None = None,
        end_line: int | None = None,
        with_line_numbers: bool = True,
    ) -> str:
        """Read a file within the repository, returning content with optional line range."""
        safe_path = self._resolve_safe(path)
        if not safe_path.is_file():
            raise FileNotFoundError(f"File not found: {path}")

        try:
            content = safe_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            # Binary or non-utf8 files
            return f"[Binary or non-UTF-8 file: {path} ({safe_path.stat().st_size} bytes)]"

        lines = content.splitlines()
        total_lines = len(lines)

        s_idx = max(1, start_line) if start_line is not None else 1
        e_idx = min(total_lines, end_line) if end_line is not None else total_lines

        if s_idx > total_lines or (end_line is not None and s_idx > e_idx):
            return ""

        selected = lines[s_idx - 1 : e_idx]
        if not with_line_numbers:
            return "\n".join(selected)

        formatted = [f"{s_idx + i:4d} | {line}" for i, line in enumerate(selected)]
        return "\n".join(formatted)

    def search_code(
        self,
        query: str,
        path_prefix: str = "",
        is_regex: bool = False,
        case_sensitive: bool = False,
        max_results: int = 50,
    ) -> list[dict[str, Any]]:
        """Search repository source files for substring or regex patterns."""
        if not query:
            return []

        search_root = self._resolve_safe(path_prefix)
        if not search_root.exists():
            return []

        flags = 0 if case_sensitive else re.IGNORECASE
        pattern = re.compile(query if is_regex else re.escape(query), flags)

        results: list[dict[str, Any]] = []

        # Single file search
        if search_root.is_file():
            files_to_search = [search_root]
        else:
            files_to_search = []
            for root, dirs, files in os.walk(search_root):
                dirs[:] = [d for d in dirs if d not in EXCLUDED_DIRS and not d.startswith(".")]
                for f in files:
                    files_to_search.append(Path(root) / f)

        for fpath in files_to_search:
            try:
                text = fpath.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue

            rel = str(fpath.relative_to(self.repo_root))
            for lineno, line in enumerate(text.splitlines(), start=1):
                if pattern.search(line):
                    results.append(
                        {
                            "path": rel,
                            "line_number": lineno,
                            "line_content": line.strip(),
                        }
                    )
                    if len(results) >= max_results:
                        return results

        return results

    def list_dir(
        self,
        path: str = "",
        max_depth: int = 2,
    ) -> list[dict[str, Any]]:
        """Explore directory structure up to max_depth."""
        target_dir = self._resolve_safe(path)
        if not target_dir.is_dir():
            raise NotADirectoryError(f"Not a directory: {path}")

        entries: list[dict[str, Any]] = []

        def _traverse(current: Path, depth: int) -> None:
            if depth > max_depth:
                return

            try:
                items = sorted(current.iterdir(), key=lambda p: (not p.is_dir(), p.name))
            except OSError:
                return

            for item in items:
                if item.name in EXCLUDED_DIRS or item.name.startswith("."):
                    continue

                rel = str(item.relative_to(self.repo_root))
                is_directory = item.is_dir()
                size = item.stat().st_size if not is_directory else 0

                entries.append(
                    {
                        "path": rel,
                        "is_dir": is_directory,
                        "size_bytes": size,
                    }
                )

                if is_directory and depth < max_depth:
                    _traverse(item, depth + 1)

        _traverse(target_dir, 1)
        return entries


_default_inspector = RepoInspector(Path("."))


def read_file(
    path: str | Path,
    start_line: int | None = None,
    end_line: int | None = None,
    with_line_numbers: bool = True,
) -> str:
    """Read file content with line numbers using the default repository inspector."""
    return _default_inspector.read_file(
        path,
        start_line=start_line,
        end_line=end_line,
        with_line_numbers=with_line_numbers,
    )


def search_code(
    query: str,
    path_prefix: str = "",
    is_regex: bool = False,
    case_sensitive: bool = False,
    max_results: int = 50,
) -> list[dict[str, Any]]:
    """Search code across the repository using the default repository inspector."""
    return _default_inspector.search_code(
        query=query,
        path_prefix=path_prefix,
        is_regex=is_regex,
        case_sensitive=case_sensitive,
        max_results=max_results,
    )


def list_dir(path: str = "", max_depth: int = 2) -> list[dict[str, Any]]:
    """List directory entries using the default repository inspector."""
    return _default_inspector.list_dir(path=path, max_depth=max_depth)
