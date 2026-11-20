"""Query expansion utilities for error signatures, tracebacks, and symbols.

Extracts high-signal identifiers such as Python exceptions, traceback frame
file paths, function names, and code symbols to boost retrieval recall.
"""

from __future__ import annotations

import re
from pathlib import Path

# Regex matching traceback frames: File "path/to/file.py", line 123, in func_name
TRACEBACK_FRAME_REGEX = re.compile(
    r'File\s+["\']?([^"\'\n]+)["\']?,\s+line\s+\d+(?:,\s+in\s+([a-zA-Z_][a-zA-Z0-9_]*))?',
    re.IGNORECASE,
)

# Regex matching Python built-in and common exception classes
EXCEPTION_REGEX = re.compile(
    r"\b([A-Z][a-zA-Z0-9]*(?:Error|Exception|Warning))\b"
)

# Regex matching backtick symbols like `foo_bar`, `module.function()`, `file.py`
BACKTICK_SYMBOL_REGEX = re.compile(
    r"`([a-zA-Z_][a-zA-Z0-9_\.]*(?:\(\))?)`"
)


def extract_traceback_symbols(issue_text: str) -> list[str]:
    """Extract file references, function names, and exception types from issue text.

    Args:
        issue_text: The raw text of the issue (body, comments, or title).

    Returns:
        A deduplicated list of high-signal symbols and paths in discovery order.
    """
    if not issue_text:
        return []

    discovered: dict[str, None] = {}

    def _add_symbol(sym: str) -> None:
        cleaned = sym.strip("`'\"() ")
        if cleaned and len(cleaned) > 1 and cleaned not in discovered:
            discovered[cleaned] = None

    # 1. Traceback frames: extract file paths and function names
    for match in TRACEBACK_FRAME_REGEX.finditer(issue_text):
        file_path_str = match.group(1).strip()
        func_name = match.group(2)

        if func_name:
            _add_symbol(func_name)

        # Extract file path and individual path parts
        p = Path(file_path_str)
        _add_symbol(p.name)
        if p.stem:
            _add_symbol(p.stem)
        for part in p.parts:
            # Skip root/drive indicators or generic words like 'site-packages'
            if part and part not in ("/", "\\", "site-packages", "lib", "python3"):
                _add_symbol(part)

    # 2. Python exception classes
    for match in EXCEPTION_REGEX.finditer(issue_text):
        _add_symbol(match.group(1))

    # 3. Backtick code symbols
    for match in BACKTICK_SYMBOL_REGEX.finditer(issue_text):
        raw = match.group(1)
        _add_symbol(raw)
        # Also split dotted symbol (e.g., marimo.server.api)
        if "." in raw:
            for piece in raw.split("."):
                _add_symbol(piece)

    return list(discovered.keys())


def expand_query(
    issue_title: str,
    issue_body: str,
    boost_weight: int = 2,
) -> str:
    """Combine issue title, body, and boosted traceback error symbols.

    Args:
        issue_title: Issue title string.
        issue_body: Issue body string.
        boost_weight: Multiplier for repeating high-signal extracted symbols.

    Returns:
        Expanded query string containing original text plus repeated error terms.
    """
    base_text = f"{issue_title}\n{issue_body}".strip()
    if not issue_body and not issue_title:
        return ""

    combined_text = f"{issue_title}\n{issue_body}"
    symbols = extract_traceback_symbols(combined_text)

    if not symbols or boost_weight <= 0:
        return base_text

    # Repeat extracted symbols according to boost_weight
    boosted_tokens: list[str] = []
    for _ in range(boost_weight):
        boosted_tokens.extend(symbols)

    expansion_segment = " ".join(boosted_tokens)
    return f"{base_text}\n\n{expansion_segment}".strip()
