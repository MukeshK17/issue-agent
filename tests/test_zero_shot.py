"""Unit tests for agent/zero_shot.py."""

from pathlib import Path

from agent.context_budget import CodeSnippet
from agent.llm import MockLLMProvider
from agent.zero_shot import solve_issue_zero_shot


def test_zero_shot_successful_patch() -> None:
    task = {
        "pr": 201,
        "issue_title": "Fix off-by-one in index calculation",
        "issue_body": "Range should be inclusive of the final element.",
    }
    snippet = CodeSnippet(
        path="marimo/utils.py",
        content="def get_slice(items):\n    return items[0:len(items)-1]\n",
        start_line=1,
        end_line=2,
    )
    diff_text = (
        "--- a/marimo/utils.py\n"
        "+++ b/marimo/utils.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def get_slice(items):\n"
        "-    return items[0:len(items)-1]\n"
        "+    return items[0:len(items)]\n"
    )
    mock_reply = f"Here is the diff to resolve the off-by-one bug:\n```diff\n{diff_text}```"
    llm = MockLLMProvider(responses=[mock_reply], model="gpt-4o-mini")

    res = solve_issue_zero_shot(task, code_context=[snippet], llm=llm)

    assert res.success is True
    assert res.patch is not None
    assert "--- a/marimo/utils.py" in res.patch
    assert res.prompt_tokens > 0
    assert res.completion_tokens > 0
    assert res.cost_usd > 0.0
    assert res.latency_ms >= 0.0
    assert res.error is None


def test_zero_shot_with_string_context() -> None:
    task = {"pr": 202, "issue_title": "Update title", "issue_body": "Need new title"}
    raw_context = "def get_title(): return 'old'"
    diff_text = "--- a/title.py\n+++ b/title.py\n@@ -1 +1 @@\n-def get_title(): return 'old'\n+def get_title(): return 'new'"
    llm = MockLLMProvider(responses=[f"```diff\n{diff_text}\n```"])

    res = solve_issue_zero_shot(task, code_context=raw_context, llm=llm)
    assert res.success is True
    assert res.patch is not None
    assert "def get_title(): return 'new'" in res.patch


def test_zero_shot_failure_no_patch() -> None:
    task = {"pr": 203, "issue_title": "Unclear issue", "issue_body": "No idea"}
    llm = MockLLMProvider(responses=["I don't know how to fix this without more context."])

    res = solve_issue_zero_shot(task, code_context=[], llm=llm)
    assert res.success is False
    assert res.patch is None
    assert "unified git diff patch found" in str(res.error)


def test_zero_shot_search_replace_with_repo_dir(tmp_path: Path) -> None:
    target = tmp_path / "calc.py"
    target.write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    task = {"pr": 204, "issue_title": "Fix add", "issue_body": "Subtracting instead of adding"}
    edit_resp = (
        "```edit calc.py\n"
        "<<<<<<< SEARCH\n"
        "    return a - b\n"
        "=======\n"
        "    return a + b\n"
        ">>>>>>> REPLACE\n"
        "```"
    )
    llm = MockLLMProvider(responses=[edit_resp])
    res = solve_issue_zero_shot(
        task,
        code_context=[CodeSnippet(path="calc.py", content=target.read_text(), start_line=1, end_line=2)],
        llm=llm,
        repo_dir=tmp_path,
    )
    assert res.success is True
    assert res.patch is not None
    assert "+    return a + b" in res.patch
