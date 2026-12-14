"""AST and syntax validity verification for patched code.

Parses modified Python files with ast.parse() before test verification,
providing structured diagnostics on syntax, indentation, and tab errors.
"""

from __future__ import annotations

import ast
import warnings
from pathlib import Path


def check_source_syntax(
    source_code: str,
    filename: str = "<patch>",
) -> tuple[bool, str | None]:
    """Check syntax of raw Python source code in-memory using ast.parse().

    Args:
        source_code: String of Python source code to validate.
        filename: Optional identifier for error reporting.

    Returns:
        A tuple of (is_valid, diagnostic_message). If valid, diagnostic is None.
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            ast.parse(source_code, filename=filename)
    except (SyntaxError, IndentationError, TabError) as exc:
        lineno = exc.lineno or 0
        offset = exc.offset or 1
        line_text = exc.text.rstrip() if exc.text else ""
        error_name = type(exc).__name__

        diagnostic_lines = [
            f"Syntax validation failed in {filename}:{lineno}:{offset}",
            f"{error_name}: {exc.msg}",
        ]
        if line_text:
            diagnostic_lines.append(f"  {line_text}")
            caret_pad = max(0, offset - 1)
            diagnostic_lines.append(f"  {' ' * caret_pad}^")

        return False, "\n".join(diagnostic_lines)

    return True, None


def check_file_syntax(
    file_path: Path,
    display_name: str | None = None,
) -> tuple[bool, str | None]:
    """Check syntax of a single Python file using ast.parse().

    Args:
        file_path: Path to the target file.
        display_name: Optional relative path/label for diagnostic output.

    Returns:
        A tuple of (is_valid, diagnostic_message). If valid, diagnostic is None.
    """
    if file_path.suffix != ".py":
        return True, None

    if not file_path.is_file():
        return False, f"File not found: {file_path}"

    try:
        content = file_path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        return False, f"Encoding error in {file_path}: {exc}"

    return check_source_syntax(content, filename=display_name or file_path.name)


def check_patch_syntax(
    repo_dir: Path,
    modified_files: list[str],
) -> tuple[bool, str | None]:
    """Validate AST syntax for all modified Python files in a patched repository.

    Args:
        repo_dir: Root directory of the repository.
        modified_files: List of file paths relative to repo_dir.

    Returns:
        (True, None) if all Python files are syntactically valid.
        (False, diagnostic) on the first syntax/parsing failure.
    """
    diagnostics: list[str] = []

    for rel_path in modified_files:
        target = repo_dir / rel_path
        is_valid, diagnostic = check_file_syntax(target, display_name=rel_path)
        if not is_valid and diagnostic:
            diagnostics.append(diagnostic)

    if diagnostics:
        return False, "\n\n".join(diagnostics)

    return True, None
