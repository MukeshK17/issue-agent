"""Test-feedback iterative repair loop for autonomous code generation agents.

Observes test failures and tracebacks on candidate patches and iteratively
prompts the LLM to refine the patch until all fail-to-pass tests pass or the
retry budget is exhausted.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agent.eval_patch import EvalPatchResult, evaluate_patch
from agent.llm import ChatMessage, LLMProvider
from agent.react_loop import _format_repo_layout_note, extract_candidate_patch

logger = logging.getLogger(__name__)

REPAIR_SYSTEM_PROMPT = """You are an expert autonomous software engineer fixing issues in a Python repository.
You previously generated a patch that failed to apply or did not pass the test suite.
Your goal is to inspect the feedback/traceback and produce updated SEARCH/REPLACE edit blocks formatted as:
```edit path/to/file.py
<<<<<<< SEARCH
exact existing lines from the file (copied verbatim, WITHOUT line numbers)
=======
replacement lines
>>>>>>> REPLACE
```
Provide ONLY SEARCH/REPLACE edit block(s) for source/implementation files (do NOT edit test files or use raw unified diff @@ hunks)."""


@dataclass
class RepairIteration:
    """Record of a single repair cycle."""

    iteration: int
    patch: str
    result: EvalPatchResult
    feedback_prompt: str


@dataclass
class RepairResult:
    """Complete outcome of the iterative repair loop."""

    resolved: bool
    final_patch: str
    total_iterations: int
    history: list[RepairIteration] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0


def _find_anchor_line(lines: list[str], anchor_text: str | None) -> int | None:
    """Find a 1-indexed line in lines matching a symbol or line from anchor_text."""
    if not anchor_text:
        return None
    candidates: list[str] = []
    for raw in anchor_text.splitlines():
        stripped = raw.strip()
        if stripped.startswith(("def ", "async def ", "class ")):
            candidates.insert(0, stripped.split("(", 1)[0].split(":", 1)[0])
        elif len(stripped) >= 12 and not stripped.startswith(("```", "<<<", "===", ">>>", "---", "+++", "@@")):
            candidates.append(stripped)
    for cand in candidates[:15]:
        for idx, line in enumerate(lines, 1):
            if cand in line:
                return idx
    return None


def _extract_error_file_context(
    error_text: str | None,
    repo_dir: Path | str,
    max_lines: int = 160,
    full_file_limit: int = 250,
    anchor_text: str | None = None,
) -> str:
    """Attach a line-numbered excerpt of a referenced file when patch application fails."""
    if not error_text:
        return ""
    rel_path: str | None = None
    file_path: Path | None = None
    repo_root = Path(repo_dir)
    for m in re.finditer(r"([A-Za-z0-9_./-]+\.py)", error_text):
        cand = m.group(1)
        cand_path = repo_root / cand
        if cand_path.is_file():
            rel_path = cand
            file_path = cand_path
            break
    if rel_path is None or file_path is None:
        return ""
    try:
        lines = file_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return ""
    if not lines:
        return ""

    if len(lines) <= full_file_limit:
        start = 1
        end = len(lines)
    else:
        line_match = re.search(r"(?:at|near) line (\d+)", error_text)
        if line_match:
            center = max(1, int(line_match.group(1)))
            start = max(1, center - max_lines // 2)
        elif (anchor_line := _find_anchor_line(lines, anchor_text)) is not None:
            start = max(1, anchor_line - max_lines // 2)
        else:
            start = 1
        end = min(len(lines), start + max_lines - 1)
    numbered = "\n".join(f"{idx:>4} | {lines[idx - 1]}" for idx in range(start, end + 1))
    return (
        f"\nActual File Excerpt ({rel_path}#L{start}-L{end} of {len(lines)} lines):\n"
        f"```python\n{numbered}\n```\n"
    )


def _format_numbered_excerpt(rel_path: str, lines: list[str], center_line: int, max_lines: int) -> str:
    start = max(1, center_line - max_lines // 2)
    end = min(len(lines), start + max_lines - 1)
    numbered = "\n".join(f"{idx:>4} | {lines[idx - 1]}" for idx in range(start, end + 1))
    return (
        f"\nActual File Excerpt ({rel_path}#L{start}-L{end} of {len(lines)} lines):\n"
        f"```python\n{numbered}\n```\n"
    )


def _extract_traceback_file_contexts(
    failure_details: dict[str, str],
    repo_dir: Path | str,
    max_files: int = 2,
    max_lines: int = 80,
) -> list[str]:
    """Extract line-numbered source excerpts referenced in pytest failure tracebacks."""
    repo_root = Path(repo_dir).resolve()
    seen_files: set[str] = set()
    excerpts: list[str] = []

    patterns = (
        re.compile(r'File "([^"]+\.py)", line (\d+)'),
        re.compile(r"([A-Za-z0-9_./-]+\.py):(\d+):"),
    )

    for detail in list(failure_details.values())[:5]:
        for pat in patterns:
            for m in pat.finditer(detail):
                raw_path, line_str = m.group(1), m.group(2)
                cand = Path(raw_path)
                if cand.is_absolute():
                    try:
                        rel_path = str(cand.resolve().relative_to(repo_root)).replace("\\", "/")
                    except ValueError:
                        continue
                else:
                    rel_path = raw_path.lstrip("./").replace("\\", "/")

                if (
                    rel_path in seen_files
                    or rel_path.startswith(("tests/", "test/"))
                    or Path(rel_path).name.startswith("test_")
                ):
                    continue

                file_path = repo_root / rel_path
                if not file_path.is_file():
                    continue
                try:
                    lines = file_path.read_text(encoding="utf-8").splitlines()
                except OSError:
                    continue
                if not lines:
                    continue

                seen_files.add(rel_path)
                excerpts.append(
                    _format_numbered_excerpt(rel_path, lines, max(1, int(line_str)), max_lines)
                )
                if len(excerpts) >= max_files:
                    return excerpts

    return excerpts


def format_test_feedback(
    result: EvalPatchResult,
    repo_dir: Path | str | None = None,
    anchor_text: str | None = None,
) -> str:
    """Format evaluation errors and test failures into an actionable feedback prompt."""
    parts = ["### Test Execution Feedback"]
    if result.apply_error:
        parts.append(f"Patch Application Error:\n{result.apply_error}\n")
        if repo_dir is not None:
            excerpt = _extract_error_file_context(
                result.apply_error,
                repo_dir=repo_dir,
                anchor_text=anchor_text,
            )
            if excerpt:
                parts.append(excerpt)
    if result.test_error:
        parts.append(f"Test Execution Error:\n{result.test_error}\n")
        if repo_dir is not None:
            excerpt = _extract_error_file_context(result.test_error, repo_dir=repo_dir)
            if excerpt:
                parts.append(excerpt)

    if result.test_results:
        unresolved = [
            f"- {k}: {v}"
            for k, v in result.test_results.items()
            if v != "pass"
        ]
        if unresolved:
            parts.append("Failing / Unresolved Tests:")
            parts.extend(unresolved)

    if result.failure_details:
        parts.append("\nPytest Failure Tracebacks:")
        for test_id, detail in list(result.failure_details.items())[:5]:
            parts.append(f"--- {test_id} ---\n{detail}")
        if repo_dir is not None:
            parts.extend(_extract_traceback_file_contexts(result.failure_details, repo_dir=repo_dir))

    if result.pass_to_pass_regressions:
        parts.append("Regressions on Existing Tests (Must Not Break):")
        for reg in result.pass_to_pass_regressions:
            parts.append(f"- {reg}")

    parts.append(
        "\nPlease diagnose the root cause and provide corrected SEARCH/REPLACE edit block(s) "
        "using exact lines from the file (do not use raw unified diff @@ hunks)."
    )
    return "\n".join(parts)


def run_repair_loop(
    task: dict[str, Any],
    initial_patch: str,
    llm: LLMProvider,
    max_retries: int = 3,
    repo_dir: Path | str = "data/marimo",
    eval_fn: Callable[..., EvalPatchResult] = evaluate_patch,
    initial_error: str | None = None,
    source_prefix: str = "",
    test_prefix: str = "",
) -> RepairResult:
    """Execute test-feedback repair loop up to max_retries.

    Args:
        task: Benchmark task dictionary.
        initial_patch: Initial candidate unified diff from agent.
        llm: Configured LLMProvider instance.
        max_retries: Maximum number of repair attempts (default 3).
        repo_dir: Sandboxed repository checkout directory.
        eval_fn: Evaluation function to test candidate patches (defaults to evaluate_patch).

    Returns:
        RepairResult detailing resolution status, final patch, and iteration history.
    """
    history: list[RepairIteration] = []
    current_patch = initial_patch

    # Initial evaluation
    if not initial_patch.strip() and initial_error:
        initial_res = EvalPatchResult(applied=False, resolved=False, apply_error=initial_error)
    else:
        initial_res = eval_fn(task, current_patch, repo_dir=repo_dir)
    history.append(
        RepairIteration(
            iteration=0,
            patch=current_patch,
            result=initial_res,
            feedback_prompt="",
        )
    )

    if initial_res.resolved:
        return RepairResult(
            resolved=True,
            final_patch=current_patch,
            total_iterations=0,
            history=history,
        )

    # Conversation history for multi-turn repair
    issue_desc = task.get("problem_statement", task.get("issue_body", "Fix the reported issue."))
    repair_sys_prompt = REPAIR_SYSTEM_PROMPT + _format_repo_layout_note(source_prefix, test_prefix)
    messages: list[ChatMessage] = [
        ChatMessage(role="system", content=repair_sys_prompt),
        ChatMessage(
            role="user",
            content=f"Task Description:\n{issue_desc}\n\nCandidate Patch:\n```diff\n{current_patch}\n```",
        ),
    ]

    disallowed_paths = {str(p).lstrip("./") for p in task.get("test_files", []) if p} or None
    last_response_text = current_patch
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_cost_usd = 0.0
    for iteration in range(1, max_retries + 1):
        feedback = format_test_feedback(
            history[-1].result,
            repo_dir=repo_dir,
            anchor_text=last_response_text,
        )
        messages.append(ChatMessage(role="user", content=feedback))

        logger.info(f"Repair loop iteration {iteration}/{max_retries}")
        response = llm.complete(messages=messages, temperature=0.1)
        total_prompt_tokens += response.prompt_tokens
        total_completion_tokens += response.completion_tokens
        total_cost_usd += response.cost_usd
        last_response_text = response.content
        messages.append(ChatMessage(role="assistant", content=response.content))

        refined_diff, patch_err = extract_candidate_patch(
            response.content, repo_dir=repo_dir, disallowed_paths=disallowed_paths
        )
        if refined_diff is None or not refined_diff.strip():
            err_msg = patch_err or "No SEARCH/REPLACE edit block was found in your response."
            logger.warning(f"Repair loop patch extraction error: {err_msg}")
            eval_res = EvalPatchResult(applied=False, resolved=False, apply_error=err_msg)
            history.append(
                RepairIteration(
                    iteration=iteration,
                    patch=current_patch,
                    result=eval_res,
                    feedback_prompt=feedback,
                )
            )
            continue

        current_patch = refined_diff
        eval_res = eval_fn(task, current_patch, repo_dir=repo_dir)

        history.append(
            RepairIteration(
                iteration=iteration,
                patch=current_patch,
                result=eval_res,
                feedback_prompt=feedback,
            )
        )

        if eval_res.resolved:
            return RepairResult(
                resolved=True,
                final_patch=current_patch,
                total_iterations=iteration,
                history=history,
                prompt_tokens=total_prompt_tokens,
                completion_tokens=total_completion_tokens,
                cost_usd=total_cost_usd,
            )

    return RepairResult(
        resolved=False,
        final_patch=current_patch,
        total_iterations=max_retries,
        history=history,
        prompt_tokens=total_prompt_tokens,
        completion_tokens=total_completion_tokens,
        cost_usd=total_cost_usd,
    )
