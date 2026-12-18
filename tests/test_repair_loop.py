"""Unit tests for agent.repair_loop test-feedback repair engine."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

from agent.eval_patch import EvalPatchResult
from agent.llm import LLMResponse
from agent.repair_loop import format_test_feedback, run_repair_loop


def test_format_test_feedback_complete() -> None:
    res = EvalPatchResult(
        applied=True,
        resolved=False,
        apply_error="Hunk failed",
        test_error="Execution timeout",
        test_results={"test_a": "pass", "test_b": "fail"},
        pass_to_pass_regressions=["test_c"],
    )
    feedback = format_test_feedback(res)
    assert "Hunk failed" in feedback
    assert "Execution timeout" in feedback
    assert "test_b: fail" in feedback
    assert "test_a: pass" not in feedback
    assert "test_c" in feedback


def test_repair_loop_already_resolved() -> None:
    task = {"issue_body": "Fix bug", "fail_to_pass": ["test_x"]}
    mock_eval = MagicMock(return_value=EvalPatchResult(applied=True, resolved=True))
    mock_llm = MagicMock()

    result = run_repair_loop(
        task=task,
        initial_patch="diff --git a/foo.py b/foo.py",
        llm=mock_llm,
        eval_fn=mock_eval,
    )

    assert result.resolved
    assert result.total_iterations == 0
    assert len(result.history) == 1
    mock_llm.complete.assert_not_called()


def test_repair_loop_resolves_after_first_retry() -> None:
    task = {"issue_body": "Fix bug", "fail_to_pass": ["test_x"]}

    eval_results = [
        EvalPatchResult(
            applied=True,
            resolved=False,
            test_results={"test_x": "fail"},
        ),
        EvalPatchResult(
            applied=True,
            resolved=True,
            test_results={"test_x": "pass"},
        ),
    ]

    def mock_eval(*_args: Any, **_kwargs: Any) -> EvalPatchResult:
        return eval_results.pop(0)

    mock_llm = MagicMock()
    mock_llm.complete.return_value = LLMResponse(
        content="Here is the fix:\n```diff\n--- a/foo.py\n+++ b/foo.py\n@@ -1 +1 @@\n-old\n+new\n```",
        prompt_tokens=100,
        completion_tokens=50,
        cost_usd=0.001,
        model="mock",
    )

    result = run_repair_loop(
        task=task,
        initial_patch="original diff",
        llm=mock_llm,
        max_retries=3,
        eval_fn=mock_eval,
    )

    assert result.resolved
    assert result.total_iterations == 1
    assert len(result.history) == 2
    assert "--- a/foo.py" in result.final_patch
    assert mock_llm.complete.call_count == 1


def test_repair_loop_exhausts_retries() -> None:
    task = {"issue_body": "Fix bug", "fail_to_pass": ["test_x"]}
    fail_res = EvalPatchResult(
        applied=True,
        resolved=False,
        test_results={"test_x": "fail"},
    )
    mock_eval = MagicMock(return_value=fail_res)

    mock_llm = MagicMock()
    mock_llm.complete.return_value = LLMResponse(
        content="Still cannot fix:\n```diff\n--- a/foo.py\n+++ b/foo.py\n@@ -1 +1 @@\n-bad\n+worse\n```",
        prompt_tokens=100,
        completion_tokens=50,
        cost_usd=0.001,
        model="mock",
    )

    result = run_repair_loop(
        task=task,
        initial_patch="original diff",
        llm=mock_llm,
        max_retries=2,
        eval_fn=mock_eval,
    )

    assert not result.resolved
    assert result.total_iterations == 2
    assert len(result.history) == 3
    assert mock_llm.complete.call_count == 2


def test_format_test_feedback_attaches_file_excerpt(tmp_path: Path) -> None:
    src = tmp_path / "pkg" / "mod.py"
    src.parent.mkdir(parents=True)
    src.write_text("line1 = 1\nline2 = 2\nline3 = 3\n", encoding="utf-8")

    res = EvalPatchResult(
        applied=False,
        resolved=False,
        apply_error="SEARCH block #1 did not match any lines in pkg/mod.py.",
    )
    feedback = format_test_feedback(res, repo_dir=tmp_path)
    assert "Actual File Excerpt (pkg/mod.py#L1-L3 of 3 lines)" in feedback
    assert "   2 | line2 = 2" in feedback


def test_format_test_feedback_centers_on_anchor_symbol_for_large_files(tmp_path: Path) -> None:
    src = tmp_path / "pkg" / "large.py"
    src.parent.mkdir(parents=True)
    lines = [f"pad_{i} = {i}" for i in range(1, 301)]
    lines[279] = "def target_handler(x):"
    lines[280] = "    return x + 1"
    src.write_text("\n".join(lines) + "\n", encoding="utf-8")

    res = EvalPatchResult(
        applied=False,
        resolved=False,
        apply_error="SEARCH block #1 did not match any lines in pkg/large.py.",
    )
    anchor = "```edit pkg/large.py\n<<<<<<< SEARCH\ndef target_handler(x):\n    return x\n=======\n"
    feedback = format_test_feedback(res, repo_dir=tmp_path, anchor_text=anchor)
    assert "def target_handler(x):" in feedback
    assert "#L200-L300 of 300 lines" in feedback
    assert "do not use raw unified diff" in feedback


def test_format_test_feedback_includes_pytest_tracebacks() -> None:
    res = EvalPatchResult(
        applied=True,
        resolved=False,
        test_results={"tests.test_router::test_ctx": "fail"},
        failure_details={
            "tests.test_router::test_ctx": "AssertionError: _load_initial_state called twice"
        },
    )
    feedback = format_test_feedback(res)
    assert "Pytest Failure Tracebacks:" in feedback
    assert "--- tests.test_router::test_ctx ---" in feedback
    assert "_load_initial_state called twice" in feedback


def test_format_test_feedback_centers_on_near_line_and_suggested_file(tmp_path: Path) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    target = pkg / "big.py"
    lines = [f"line_{i} = {i}" for i in range(1, 301)]
    lines[249] = "def target_fn(): pass"
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")

    res_near = EvalPatchResult(
        applied=False,
        resolved=False,
        apply_error="SEARCH block #1 did not match any lines in pkg/big.py. (closest match near line 250)",
    )
    fb_near = format_test_feedback(res_near, repo_dir=tmp_path)
    assert "def target_fn(): pass" in fb_near
    assert "pkg/big.py#L170-L300" in fb_near

    res_suggest = EvalPatchResult(
        applied=False,
        resolved=False,
        apply_error="Target file 'big.py' does not exist in repository. Did you mean: pkg/big.py?",
    )
    fb_suggest = format_test_feedback(res_suggest, repo_dir=tmp_path)
    assert "Actual File Excerpt (pkg/big.py#" in fb_suggest


def test_repair_loop_records_missing_block_error_instead_of_re_evaluating() -> None:
    from agent.llm import MockLLMProvider
    from agent.repair_loop import run_repair_loop

    eval_calls = 0

    def fake_eval(task: dict[str, object], patch: str, repo_dir: object = None) -> EvalPatchResult:
        nonlocal eval_calls
        eval_calls += 1
        return EvalPatchResult(applied=False, resolved=False, apply_error="bad patch")

    llm = MockLLMProvider(default_response="I think you should check foo.py.")
    res = run_repair_loop(
        task={"pr_id": 1, "problem_statement": "Fix"},
        initial_patch="--- a/foo.py\n+++ b/foo.py\n",
        llm=llm,
        max_retries=1,
        eval_fn=fake_eval,
    )
    assert not res.resolved
    assert eval_calls == 1
    assert res.history[-1].result.apply_error == "No SEARCH/REPLACE edit block was found in your response."


def test_format_test_feedback_attaches_traceback_source_excerpts(tmp_path: Path) -> None:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "tests").mkdir()
    src_file = tmp_path / "pkg" / "core.py"
    src_lines = [f"v_{i} = {i}" for i in range(1, 151)]
    src_lines[99] = "def compute(): return 0"
    src_file.write_text("\n".join(src_lines) + "\n", encoding="utf-8")
    (tmp_path / "tests" / "test_core.py").write_text("def test_compute(): assert False\n", encoding="utf-8")

    res = EvalPatchResult(
        applied=True,
        resolved=False,
        failure_details={
            "tests/test_core.py::test_compute": (
                "tests/test_core.py:1: in test_compute\n"
                "pkg/core.py:100: AssertionError\n"
            )
        },
    )
    feedback = format_test_feedback(res, repo_dir=tmp_path)
    assert "Actual File Excerpt (pkg/core.py#" in feedback
    assert "def compute(): return 0" in feedback
    assert "Actual File Excerpt (tests/test_core.py" not in feedback
