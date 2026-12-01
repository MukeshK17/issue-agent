"""Offline unit tests for agent/context_budget.py."""

from __future__ import annotations

from agent.context_budget import (
    CodeSnippet,
    estimate_tokens,
    pack_context,
    truncate_text,
)


def test_estimate_tokens() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("hello world") > 0
    # ~38 chars is ~10 tokens
    text = "a" * 38
    assert estimate_tokens(text) == 10


def test_truncate_text() -> None:
    short_text = "def add(a, b): return a + b"
    assert truncate_text(short_text, max_tokens=50) == short_text

    long_text = "line\n" * 100
    truncated = truncate_text(long_text, max_tokens=20)
    assert "... [truncated] ..." in truncated
    assert estimate_tokens(truncated) <= 25


def test_pack_context_all_fit() -> None:
    system = "You are a helpful coding assistant."
    issue = "Fix IndexError in array index"
    feedback = "AssertionError on line 12"
    snippets = [
        CodeSnippet(path="src/math.py", content="def add(): pass", start_line=1, end_line=1),
        CodeSnippet(path="src/util.py", content="def helper(): pass", start_line=1, end_line=1),
    ]

    packed = pack_context(
        system_prompt=system,
        issue_text=issue,
        feedback_text=feedback,
        snippets=snippets,
        total_budget=4000,
    )

    assert packed.system_prompt == system
    assert packed.issue_text == issue
    assert packed.feedback_text == feedback
    assert len(packed.included_snippets) == 2
    rendered = packed.render()
    assert "### SYSTEM INSTRUCTIONS" in rendered
    assert "### PROBLEM DESCRIPTION" in rendered
    assert "### EXECUTION FEEDBACK" in rendered
    assert "### RELEVANT CODE CONTEXT" in rendered
    assert "src/math.py" in rendered


def test_pack_context_preserves_snippet_boundaries() -> None:
    system = "Instructions"
    issue = "Bug"
    # Small budget: enough for system and issue and only 1 snippet
    s1 = CodeSnippet(path="s1.py", content="x = 1\n" * 10)  # ~15 tokens
    s2 = CodeSnippet(path="s2.py", content="y = 2\n" * 100) # ~150 tokens

    packed = pack_context(
        system_prompt=system,
        issue_text=issue,
        snippets=[s1, s2],
        total_budget=50,  # can fit s1, cannot fit s2
    )

    assert len(packed.included_snippets) == 1
    assert packed.included_snippets[0].path == "s1.py"


def test_pack_context_truncates_oversized_issue() -> None:
    system = "System prompt"
    huge_issue = "Error traceback:\n" + ("  frame info at line\n" * 500)

    packed = pack_context(
        system_prompt=system,
        issue_text=huge_issue,
        max_issue_tokens=50,
        total_budget=1000,
    )

    assert "... [truncated] ..." in packed.issue_text
    assert estimate_tokens(packed.issue_text) <= 60


def test_packed_context_to_dict() -> None:
    s = CodeSnippet(path="test.py", content="a = 1", start_line=1, end_line=1)
    packed = pack_context(
        system_prompt="sys",
        issue_text="iss",
        snippets=[s],
        total_budget=500,
    )

    d = packed.to_dict()
    assert d["included_snippets_count"] == 1
    assert len(d["snippets"]) == 1
    assert d["snippets"][0]["path"] == "test.py"


def test_pack_context_deduplicates_overlapping_snippets() -> None:
    s1 = CodeSnippet(path="app.py", content="def a():\n    return 1\n", start_line=1, end_line=2)
    s2 = CodeSnippet(path="app.py", content="    return 1\n# extra\n", start_line=2, end_line=3)
    s3 = CodeSnippet(path="dup.py", content="def a():\n    return 1\n", start_line=1, end_line=2)

    packed = pack_context(
        system_prompt="sys",
        issue_text="iss",
        snippets=[s1, s2, s3],
        total_budget=500,
        deduplicate=True,
    )
    assert len(packed.included_snippets) == 1
    assert packed.included_snippets[0].end_line == 3
    assert "# extra" in packed.included_snippets[0].content


def test_pack_context_preserves_distinct_default_snippets() -> None:
    s1 = CodeSnippet(path="app.py", content="def alpha():\n    return 1\n")
    s2 = CodeSnippet(path="app.py", content="class Beta:\n    value = 'two'\n")
    s3 = CodeSnippet(path="one.py", content="ALPHA = 1")
    s4 = CodeSnippet(path="one.py", content="BETA_SETTING = 'prod'")

    packed = pack_context(
        system_prompt="sys",
        issue_text="iss",
        snippets=[s1, s2, s3, s4],
        total_budget=500,
        deduplicate=True,
    )
    assert len(packed.included_snippets) == 4
    assert packed.included_snippets[0].end_line == 2
    assert packed.included_snippets[1].end_line == 2

    # Single multiline snippet should also normalize its end line
    single = pack_context(
        system_prompt="sys",
        issue_text="iss",
        snippets=[CodeSnippet(path="single.py", content="a = 1\nb = 2\nc = 3\n")],
        total_budget=500,
    )
    assert single.included_snippets[0].end_line == 3
