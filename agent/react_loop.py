"""Autonomous multi-turn ReAct (Reasoning + Acting) execution loop for repository problem-solving.

Coordinates LLM reasoning turns, tool call parsing, sandboxed execution, context budgeting,
and candidate patch extraction.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agent.context_budget import estimate_tokens, truncate_text
from agent.diff_applier import (
    apply_hunks_to_lines,
    parse_search_replace_blocks,
    parse_unified_diff,
    search_replace_to_unified_diff,
)
from agent.llm import ChatMessage, LLMProvider
from agent.parser import execute_tool_call, parse_tool_calls
from agent.syntax_guard import check_source_syntax
from agent.telemetry import SessionTelemetry
from agent.tools import RepoInspector

DEFAULT_SYSTEM_PROMPT = """You are an autonomous software engineering agent tasked with resolving GitHub issues.
You have access to read-only repository inspection tools:
- `read_file(path, start_line=None, end_line=None, with_line_numbers=True)`: Read file lines.
- `search_code(query, path_prefix="", is_regex=False, case_sensitive=False, max_results=50)`: Search repository for keywords or regex.
- `list_dir(path="", max_depth=2)`: Explore directory structure.

To execute tools, output one or more JSON blocks like:
```json
{
  "tool": "search_code",
  "args": {
    "query": "relevant_symbol"
  }
}
```
Start with `search_code` to locate relevant files/symbols before calling `read_file`. When reading large files, pass `start_line` and `end_line`. You may emit multiple ```json blocks in a single turn to inspect files efficiently.

When you have diagnosed the issue and are confident in your solution, output one or more SEARCH/REPLACE edit blocks formatted like:
```edit path/to/file.py
<<<<<<< SEARCH
exact existing lines from the file (copied verbatim, without line numbers)
=======
replacement lines
>>>>>>> REPLACE
```
Do not use raw unified diff (`@@`) hunks; always use SEARCH/REPLACE blocks with exact lines copied from `read_file`.
Edit ONLY source/implementation files; do NOT edit test files (`tests/...`) because evaluation runs against the benchmark test suite.
"""

DIFF_BLOCK_REGEX = re.compile(r"```(?:diff|patch)?\s*\n(--- [^\n]+\n\+\+\+ [^\n]+[\s\S]*?)\n```", re.IGNORECASE)
RAW_DIFF_REGEX = re.compile(r"(--- a/[^\n]+\n\+\+\+ b/[^\n]+[\s\S]+)", re.MULTILINE)


@dataclass
class AgentRunResult:
    """Outcome of an autonomous agent execution run."""

    success: bool
    patch: str | None
    turns: int
    telemetry: SessionTelemetry
    conversation: list[ChatMessage] = field(default_factory=list)
    error: str | None = None


def extract_diff_patch(text: str) -> str | None:
    """Extract unified git diff from model generation text or markdown blocks."""
    # 1. Search for ```diff block
    match = DIFF_BLOCK_REGEX.search(text)
    if match:
        return match.group(1).strip()

    # 2. Search for raw git diff headers
    raw_match = RAW_DIFF_REGEX.search(text)
    if raw_match:
        diff_candidate = raw_match.group(1).strip()
        # Clean trailing markdown fences if any
        if diff_candidate.endswith("```"):
            diff_candidate = diff_candidate[:-3].strip()
        return diff_candidate

    return None


def _find_disallowed_paths(paths: list[str], disallowed_paths: set[str]) -> list[str]:
    bad: list[str] = []
    for p in paths:
        norm = p.lstrip("./")
        if norm in disallowed_paths or norm.startswith(("tests/", "test/")):
            bad.append(norm)
    return bad


def _validate_patch_syntax_in_memory(patch: str, repo_dir: Path) -> str | None:
    """Return a syntax diagnostic if applying patch to Python files in repo_dir fails AST parsing."""
    for fp in parse_unified_diff(patch):
        rel_path = fp.new_path
        if not rel_path or rel_path == "/dev/null" or not rel_path.endswith(".py"):
            continue
        target = repo_dir / rel_path
        if target.is_file():
            try:
                orig_lines = target.read_text(encoding="utf-8").splitlines()
            except OSError:
                continue
        else:
            orig_lines = []
        ok, new_lines, _ = apply_hunks_to_lines(orig_lines, fp.hunks)
        if not ok:
            continue
        syntax_ok, diag = check_source_syntax("\n".join(new_lines) + "\n", filename=rel_path)
        if not syntax_ok:
            return diag
    return None


def extract_candidate_patch(
    text: str,
    repo_dir: Path | str | None = None,
    disallowed_paths: set[str] | None = None,
) -> tuple[str | None, str | None]:
    """Extract a unified diff patch from SEARCH/REPLACE edit blocks or diff blocks."""
    edits = parse_search_replace_blocks(text)
    if edits:
        if disallowed_paths:
            bad = _find_disallowed_paths([e.path for e in edits], disallowed_paths)
            if bad:
                return (
                    None,
                    f"Do not edit test file(s): {', '.join(bad)}. Edit ONLY source/implementation files.",
                )
        if repo_dir is None:
            return None, "SEARCH/REPLACE edits require repo_dir to convert to unified diff."
        ok, converted_diff, conv_err = search_replace_to_unified_diff(Path(repo_dir), edits)
        if ok and converted_diff:
            syntax_err = _validate_patch_syntax_in_memory(converted_diff, Path(repo_dir))
            if syntax_err:
                return None, syntax_err
            return converted_diff, None
        return None, conv_err or "Failed to convert SEARCH/REPLACE edits."

    patch = extract_diff_patch(text)
    if patch and disallowed_paths:
        bad = _find_disallowed_paths(
            [fp.new_path for fp in parse_unified_diff(patch) if fp.new_path],
            disallowed_paths,
        )
        if bad:
            return (
                None,
                f"Do not edit test file(s): {', '.join(bad)}. Edit ONLY source/implementation files.",
            )
    if patch and repo_dir is not None:
        syntax_err = _validate_patch_syntax_in_memory(patch, Path(repo_dir))
        if syntax_err:
            return None, syntax_err
    return patch, None


def _format_repo_layout_note(source_prefix: str, test_prefix: str) -> str:
    if not source_prefix and not test_prefix:
        return ""
    parts: list[str] = []
    if source_prefix:
        parts.append(f"source files live under '{source_prefix}'")
    if test_prefix:
        parts.append(f"test files live under '{test_prefix}' (do NOT edit test files)")
    return "\nRepository Layout: " + "; ".join(parts) + "."


def run_react_agent(
    task: dict[str, Any],
    llm: LLMProvider,
    inspector: RepoInspector,
    max_turns: int = 10,
    context_budget: int = 32000,
    system_prompt: str | None = None,
    initial_context: str = "",
    source_prefix: str = "",
    test_prefix: str = "",
) -> AgentRunResult:
    """Execute autonomous ReAct loop to investigate and resolve a repository issue.

    Args:
        task: Benchmark task dictionary containing 'issue_title', 'issue_body', etc.
        llm: LLMProvider instance (or mock provider).
        inspector: Sandboxed RepoInspector instance.
        max_turns: Maximum allowed interaction turns before terminating.
        context_budget: Approximate max token budget per prompt turn.
        system_prompt: Optional custom instructions for the agent.

    Returns:
        AgentRunResult with success indicator, patch, telemetry, and full transcript.
    """
    sys_prompt = (system_prompt or DEFAULT_SYSTEM_PROMPT) + _format_repo_layout_note(
        source_prefix, test_prefix
    )
    issue_title = task.get("issue_title", "Untitled Issue")
    issue_body = task.get("issue_body", "")

    context_section = (
        f"### INITIAL RETRIEVED CANDIDATES:\n{initial_context}\n\n"
        if initial_context.strip()
        else ""
    )
    initial_prompt = (
        f"### ISSUE: {issue_title}\n\n"
        f"### DESCRIPTION:\n{issue_body}\n\n"
        f"{context_section}"
        "Please investigate the codebase using your inspection tools and generate SEARCH/REPLACE edit block(s) to resolve the issue."
    )

    messages: list[ChatMessage] = [
        ChatMessage(role="system", content=sys_prompt),
        ChatMessage(role="user", content=initial_prompt),
    ]

    telemetry = SessionTelemetry(session_id=f"react-task-{task.get('pr', 'unknown')}")
    turns_completed = 0
    final_patch_err: str | None = None
    disallowed_paths = {str(p).lstrip("./") for p in task.get("test_files", []) if p} or None

    for turn_idx in range(1, max_turns + 1):
        turns_completed = turn_idx

        # Enforce context budget on conversation history while keeping recent turns intact
        total_tokens = sum(estimate_tokens(m.content) for m in messages)
        if total_tokens > context_budget and len(messages) > 8:
            compressed_messages: list[ChatMessage] = [messages[0], messages[1]]
            for m in messages[2:-6]:
                if len(m.content) > 4800:
                    compressed_messages.append(
                        ChatMessage(role=m.role, content=truncate_text(m.content, max_tokens=1200))
                    )
                else:
                    compressed_messages.append(m)
            compressed_messages.extend(messages[-6:])
            messages = compressed_messages

        t0 = time.perf_counter()
        response = llm.complete(messages)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        telemetry.record_turn(
            model=response.model,
            prompt_tokens=response.prompt_tokens,
            completion_tokens=response.completion_tokens,
            latency_ms=latency_ms,
        )

        messages.append(ChatMessage(role="assistant", content=response.content))

        # Check if model produced a candidate patch
        candidate_patch, patch_err = extract_candidate_patch(
            response.content, repo_dir=inspector.repo_root, disallowed_paths=disallowed_paths
        )
        if candidate_patch:
            return AgentRunResult(
                success=True,
                patch=candidate_patch,
                turns=turns_completed,
                telemetry=telemetry,
                conversation=messages,
            )
        if patch_err:
            final_patch_err = patch_err
            messages.append(
                ChatMessage(
                    role="user",
                    content=(
                        f"[Patch Error]: {patch_err}\n"
                        "Please inspect the exact lines with read_file and output a corrected SEARCH/REPLACE edit block."
                    ),
                )
            )
            continue

        # On the final turn, disallow further tool execution and force a patch-only response
        if turn_idx == max_turns:
            messages.append(
                ChatMessage(
                    role="user",
                    content=(
                        "Turn budget reached. Do NOT call any tools or output JSON blocks. "
                        "Based on the files and context already observed, output ONLY your final "
                        "SEARCH/REPLACE edit block(s) for source files (do NOT edit test files or use raw @@ diffs) now."
                    ),
                )
            )
            t_final = time.perf_counter()
            final_resp = llm.complete(messages)
            telemetry.record_turn(
                model=final_resp.model,
                prompt_tokens=final_resp.prompt_tokens,
                completion_tokens=final_resp.completion_tokens,
                latency_ms=(time.perf_counter() - t_final) * 1000.0,
            )
            messages.append(ChatMessage(role="assistant", content=final_resp.content))
            final_patch, final_err = extract_candidate_patch(
                final_resp.content, repo_dir=inspector.repo_root, disallowed_paths=disallowed_paths
            )
            if final_patch:
                return AgentRunResult(
                    success=True,
                    patch=final_patch,
                    turns=turns_completed,
                    telemetry=telemetry,
                    conversation=messages,
                )
            if final_err:
                final_patch_err = final_err
                messages.append(
                    ChatMessage(
                        role="user",
                        content=(
                            f"[Patch Error]: {final_err}\n"
                            "Fix the path or SEARCH block using exact lines from the context already observed "
                            "and output ONLY the corrected SEARCH/REPLACE edit block(s)."
                        ),
                    )
                )
                t_retry = time.perf_counter()
                retry_resp = llm.complete(messages)
                telemetry.record_turn(
                    model=retry_resp.model,
                    prompt_tokens=retry_resp.prompt_tokens,
                    completion_tokens=retry_resp.completion_tokens,
                    latency_ms=(time.perf_counter() - t_retry) * 1000.0,
                )
                messages.append(ChatMessage(role="assistant", content=retry_resp.content))
                retry_patch, retry_err = extract_candidate_patch(
                    retry_resp.content,
                    repo_dir=inspector.repo_root,
                    disallowed_paths=disallowed_paths,
                )
                if retry_patch:
                    return AgentRunResult(
                        success=True,
                        patch=retry_patch,
                        turns=turns_completed,
                        telemetry=telemetry,
                        conversation=messages,
                    )
                if retry_err:
                    final_patch_err = retry_err
            break

        # Parse and execute tool calls
        parse_result = parse_tool_calls(response.content)
        if parse_result.has_tool_calls:
            observations: list[str] = []
            for tool_call in parse_result.tool_calls:
                obs = execute_tool_call(tool_call, inspector)
                if len(obs) > 12000:
                    obs = (
                        truncate_text(obs, max_tokens=3000)
                        + "\n...[truncated; pass start_line and end_line to read specific sections]"
                    )
                observations.append(f"[Observation for {tool_call.name}]:\n{obs}")
            obs_text = "\n\n".join(observations)
            if turn_idx == max_turns - 1:
                obs_text += "\n\n[System Note: You have 1 turn remaining. Stop exploring and output your final SEARCH/REPLACE edit block now.]"
            messages.append(ChatMessage(role="user", content=obs_text))
        elif parse_result.errors:
            error_feedback = "Tool parsing failed:\n" + "\n".join(f"- {e}" for e in parse_result.errors)
            messages.append(
                ChatMessage(
                    role="user",
                    content=f"{error_feedback}\nPlease correct your tool call or provide the final SEARCH/REPLACE edit block.",
                )
            )
        else:
            messages.append(
                ChatMessage(
                    role="user",
                    content="No tool action or edit block detected. Please either call an inspection tool (e.g. read_file, search_code) or output your final SEARCH/REPLACE edit block.",
                )
            )

    return AgentRunResult(
        success=False,
        patch=None,
        turns=turns_completed,
        telemetry=telemetry,
        conversation=messages,
        error=final_patch_err or f"Exceeded maximum turn budget of {max_turns} turns without producing a patch.",
    )
