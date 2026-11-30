"""Single-prompt zero-shot baseline issue solver.

Constructs packed code context and issue prompts, invokes the LLM once without tool interaction,
and extracts a candidate unified git diff patch.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from agent.context_budget import CodeSnippet, pack_context
from agent.llm import ChatMessage, LLMProvider
from agent.react_loop import extract_diff_patch

ZERO_SHOT_SYSTEM_PROMPT = """You are an expert software engineer resolving a GitHub issue.
You are given the issue description and relevant repository code snippets.
Generate a complete, valid git unified diff patch (formatted with `--- a/...` and `+++ b/...`) that fixes the bug.
Enclose your patch inside a ```diff code block. Do not include explanation outside the patch block.
"""


@dataclass
class ZeroShotResult:
    """Result of a single-prompt zero-shot solver execution."""

    success: bool
    patch: str | None
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    latency_ms: float
    raw_response: str
    error: str | None = None


def solve_issue_zero_shot(
    task: dict[str, Any],
    code_context: list[CodeSnippet] | str,
    llm: LLMProvider,
    token_budget: int = 8000,
    temperature: float = 0.0,
    system_prompt: str | None = None,
) -> ZeroShotResult:
    """Solve an issue in a single model turn using retrieved code context.

    Args:
        task: Benchmark task dictionary containing 'issue_title', 'issue_body', etc.
        code_context: List of CodeSnippet objects or pre-formatted context string.
        llm: Configured LLMProvider instance.
        token_budget: Total allowed token budget for the packed prompt.
        temperature: Sampling temperature for model generation (default: 0.0).
        system_prompt: Optional custom system instructions.

    Returns:
        ZeroShotResult with candidate patch, cost, latency, and token metrics.
    """
    sys_prompt = system_prompt or ZERO_SHOT_SYSTEM_PROMPT
    issue_title = task.get("issue_title", "Untitled Issue")
    issue_body = task.get("issue_body", "")

    issue_text = f"Title: {issue_title}\n\nDescription:\n{issue_body}".strip()

    if isinstance(code_context, str):
        # Wrap raw string into a CodeSnippet if needed
        snippets = [CodeSnippet(path="relevant_context.py", content=code_context)]
    else:
        snippets = list(code_context)

    packed = pack_context(
        system_prompt=sys_prompt,
        issue_text=issue_text,
        snippets=snippets,
        total_budget=token_budget,
    )

    messages = [
        ChatMessage(role="system", content=packed.system_prompt),
        ChatMessage(role="user", content=f"{packed.issue_text}\n\n{packed.render()}"),
    ]

    t0 = time.perf_counter()
    response = llm.complete(messages, temperature=temperature)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    patch = extract_diff_patch(response.content)

    return ZeroShotResult(
        success=patch is not None,
        patch=patch,
        prompt_tokens=response.prompt_tokens,
        completion_tokens=response.completion_tokens,
        cost_usd=response.cost_usd,
        latency_ms=latency_ms,
        raw_response=response.content,
        error=None if patch else "No unified git diff patch found in model response.",
    )
