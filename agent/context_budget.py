"""Context window token budget manager and prompt truncation strategy.

Allocates model context window budget across system instructions, execution feedback,
issue descriptions, and retrieved code chunks, ensuring chunk boundary preservation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from retrieval.chunking import CodeChunk
from retrieval.dedup import deduplicate_chunks


def estimate_tokens(text: str) -> int:
    """Fast heuristic token count estimation (~3.8 characters per token).

    Args:
        text: Source text string.

    Returns:
        Estimated token count (integer >= 0).
    """
    if not text:
        return 0
    # Average across code and natural language in LLM tokenizers
    return max(1, math.ceil(len(text) / 3.8))


def truncate_text(
    text: str,
    max_tokens: int,
    suffix: str = "\n... [truncated] ...",
) -> str:
    """Truncate text to fit within max_tokens, appending an ellipsis indicator.

    Args:
        text: Input string.
        max_tokens: Maximum allowed token budget.
        suffix: Ellipsis marker appended when text is cut.

    Returns:
        Truncated string whose estimated tokens <= max_tokens.
    """
    if max_tokens <= 0:
        return ""

    if estimate_tokens(text) <= max_tokens:
        return text

    suffix_tokens = estimate_tokens(suffix)
    effective_budget = max(1, max_tokens - suffix_tokens)
    target_char_limit = int(effective_budget * 3.8)

    truncated = text[:target_char_limit].rstrip()
    return f"{truncated}{suffix}"


@dataclass
class CodeSnippet:
    """A retrieved code chunk or file snippet for context packing."""

    path: str
    content: str
    start_line: int = 1
    end_line: int = 1

    @property
    def estimated_tokens(self) -> int:
        return estimate_tokens(self.format())

    def format(self, with_line_numbers: bool = True) -> str:
        if with_line_numbers and self.content:
            lines = self.content.splitlines()
            body = "\n".join(
                f"{self.start_line + idx:>4} | {line}" for idx, line in enumerate(lines)
            )
        else:
            body = self.content
        return (
            f"--- File: {self.path}#L{self.start_line}-L{self.end_line} ---\n"
            f"{body}"
        )


@dataclass
class PackedContext:
    """Structured context payload ready for prompt construction."""

    system_prompt: str
    issue_text: str
    feedback_text: str
    included_snippets: list[CodeSnippet] = field(default_factory=list)
    total_tokens: int = 0

    def render(self) -> str:
        """Render complete structured prompt string."""
        sections = []
        if self.system_prompt:
            sections.append(f"### SYSTEM INSTRUCTIONS\n{self.system_prompt}")
        if self.issue_text:
            sections.append(f"### PROBLEM DESCRIPTION\n{self.issue_text}")
        if self.feedback_text:
            sections.append(f"### EXECUTION FEEDBACK\n{self.feedback_text}")
        if self.included_snippets:
            snippet_str = "\n\n".join(s.format() for s in self.included_snippets)
            sections.append(f"### RELEVANT CODE CONTEXT\n{snippet_str}")
        return "\n\n".join(sections)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_tokens": self.total_tokens,
            "included_snippets_count": len(self.included_snippets),
            "snippets": [
                {
                    "path": s.path,
                    "lines": f"L{s.start_line}-L{s.end_line}",
                    "tokens": s.estimated_tokens,
                }
                for s in self.included_snippets
            ],
        }


def deduplicate_snippets(
    snippets: list[CodeSnippet],
    similarity_threshold: float = 0.8,
    line_overlap_threshold: float = 0.5,
) -> list[CodeSnippet]:
    """Deduplicate and merge overlapping CodeSnippet candidates via retrieval.dedup."""
    if not snippets:
        return []

    chunks: list[CodeChunk] = []
    # Track original (path, is_unpositioned) so snippets constructed with default
    # (start_line=1, end_line=1) for multi-line content derive proper line counts
    # and do not collide on line 1 when unrelated.
    origin_paths: dict[str, str] = {}
    unpositioned_counter = 0

    for s in snippets:
        line_count = max(1, len(s.content.splitlines()))
        is_default_position = s.start_line == 1 and s.end_line == 1
        eff_end = (
            s.start_line + line_count - 1
            if is_default_position
            else max(s.start_line, s.end_line)
        )
        if is_default_position:
            unpositioned_counter += 1
            logical_path = f"{s.path}::__unpositioned_{unpositioned_counter}__"
            origin_paths[logical_path] = s.path
        else:
            logical_path = s.path

        chunks.append(
            CodeChunk(
                chunk_id=f"{s.path}#L{s.start_line}-L{eff_end}",
                path=logical_path,
                start_line=s.start_line,
                end_line=eff_end,
                content=s.content,
                kind="snippet",
            )
        )

    deduped = deduplicate_chunks(
        chunks,
        similarity_threshold=similarity_threshold,
        line_overlap_threshold=line_overlap_threshold,
    )
    return [
        CodeSnippet(
            path=origin_paths.get(c.path, c.path),
            content=c.content,
            start_line=c.start_line,
            end_line=c.end_line,
        )
        for c in deduped
    ]


def pack_context(
    system_prompt: str,
    issue_text: str,
    feedback_text: str = "",
    snippets: list[CodeSnippet] | None = None,
    total_budget: int = 8000,
    max_feedback_tokens: int = 2000,
    max_issue_tokens: int = 2000,
    deduplicate: bool = True,
) -> PackedContext:
    """Prioritize and pack prompt components into a fixed token budget.

    Priority order:
    1. System instructions (reserved, highest priority).
    2. Execution feedback (high priority for iterative test loops).
    3. Issue description (medium priority, gracefully truncated if needed).
    4. Code snippets (greedily packed without slicing snippets midway).

    Args:
        system_prompt: Core model instructions.
        issue_text: GitHub issue title and body.
        feedback_text: Test runner output or error diagnostics from prior iteration.
        snippets: Candidate code snippets ranked by retrieval engine.
        total_budget: Upper token ceiling for total prompt payload.
        max_feedback_tokens: Token cap allocated to test/execution feedback.
        max_issue_tokens: Token cap allocated to issue text.
        deduplicate: Whether overlapping/near-duplicate snippets are deduplicated first.

    Returns:
        PackedContext object containing bounded components and selected snippets.
    """
    snippets = deduplicate_snippets(snippets or []) if deduplicate else list(snippets or [])
    remaining = total_budget

    # 1. System prompt
    sys_tokens = estimate_tokens(system_prompt)
    if sys_tokens > remaining:
        sys_final = truncate_text(system_prompt, remaining)
        remaining = 0
    else:
        sys_final = system_prompt
        remaining -= sys_tokens

    # 2. Execution feedback
    feed_budget = min(remaining, max_feedback_tokens)
    if feedback_text and feed_budget > 0:
        feed_final = truncate_text(feedback_text, feed_budget)
        remaining -= estimate_tokens(feed_final)
    else:
        feed_final = ""

    # 3. Issue description
    issue_budget = min(remaining, max_issue_tokens)
    if issue_text and issue_budget > 0:
        issue_final = truncate_text(issue_text, issue_budget)
        remaining -= estimate_tokens(issue_final)
    else:
        issue_final = ""

    # 4. Greedily pack code snippets without cutting snippets midway
    selected_snippets: list[CodeSnippet] = []
    for snippet in snippets:
        snip_tokens = snippet.estimated_tokens
        if snip_tokens <= remaining:
            selected_snippets.append(snippet)
            remaining -= snip_tokens
        else:
            # Cannot fit whole snippet; stop greedy packing to preserve boundaries
            continue

    total_used = total_budget - remaining
    return PackedContext(
        system_prompt=sys_final,
        issue_text=issue_final,
        feedback_text=feed_final,
        included_snippets=selected_snippets,
        total_tokens=total_used,
    )
