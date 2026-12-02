"""Safety path guardrails and spending budget ceiling for live agent runs.

Enforces repository file-modification allow/deny policies on candidate diffs and
tracks hard API cost and token ceilings before patches are applied or submitted.
"""

from __future__ import annotations

import fnmatch
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from agent.diff_applier import parse_unified_diff

DEFAULT_BLOCKED_PATTERNS: tuple[str, ...] = (
    ".github/*",
    ".github/**/*",
    ".git/*",
    ".git/**/*",
    ".env",
    ".env.*",
    "*.lock",
    "package-lock.json",
    "poetry.lock",
    "uv.lock",
    "pyproject.toml",
    "setup.py",
    "setup.cfg",
    "*.pem",
    "*.key",
    "secrets/*",
    "secrets/**/*",
)


class BudgetExceededError(RuntimeError):
    """Raised when an agent run exceeds its configured token or USD spend ceiling."""


@dataclass(frozen=True)
class SafetyPolicy:
    """Configurable path and spend safety constraints for autonomous patching."""

    blocked_patterns: tuple[str, ...] = DEFAULT_BLOCKED_PATTERNS
    allowed_patterns: tuple[str, ...] = ()
    max_files_changed: int = 10
    max_cost_usd: float = 0.50
    max_total_tokens: int = 100_000

    def __post_init__(self) -> None:
        if self.max_files_changed <= 0:
            raise ValueError(f"max_files_changed must be > 0, got {self.max_files_changed}")
        if self.max_cost_usd < 0.0:
            raise ValueError(f"max_cost_usd must be >= 0, got {self.max_cost_usd}")
        if self.max_total_tokens < 0:
            raise ValueError(f"max_total_tokens must be >= 0, got {self.max_total_tokens}")


@dataclass(frozen=True)
class PathSafetyResult:
    """Outcome of checking a unified diff against a SafetyPolicy."""

    allowed: bool
    touched_files: list[str] = field(default_factory=list)
    blocked_files: list[str] = field(default_factory=list)
    reason: str | None = None


def _matches_any(rel_path: str, patterns: tuple[str, ...]) -> bool:
    posix = rel_path.replace("\\", "/")
    name = PurePosixPath(posix).name
    for pat in patterns:
        if fnmatch.fnmatch(posix, pat) or fnmatch.fnmatch(name, pat):
            return True
    return False


def _is_unsafe_path_syntax(rel_path: str) -> bool:
    if not rel_path or not rel_path.strip():
        return True
    p = Path(rel_path)
    return p.is_absolute() or ".." in p.parts


def validate_diff_safety(
    diff_text: str,
    policy: SafetyPolicy | None = None,
) -> PathSafetyResult:
    """Inspect a unified diff and enforce path allow/deny and file-count guardrails."""
    active_policy = policy or SafetyPolicy()
    patches = parse_unified_diff(diff_text)
    if not patches:
        return PathSafetyResult(
            allowed=False,
            reason="No valid file patches found in diff text.",
        )

    touched: list[str] = []
    seen: set[str] = set()
    blocked: list[str] = []

    for patch in patches:
        for candidate in (patch.old_path, patch.new_path):
            if candidate == "/dev/null":
                continue
            if candidate not in seen:
                seen.add(candidate)
                touched.append(candidate)

            if _is_unsafe_path_syntax(candidate):
                blocked.append(candidate)
                continue

            if _matches_any(candidate, active_policy.blocked_patterns):
                blocked.append(candidate)
                continue

            if active_policy.allowed_patterns and not _matches_any(
                candidate, active_policy.allowed_patterns
            ):
                blocked.append(candidate)

    dedup_blocked = list(dict.fromkeys(blocked))
    if dedup_blocked:
        return PathSafetyResult(
            allowed=False,
            touched_files=touched,
            blocked_files=dedup_blocked,
            reason=f"Patch modifies blocked or unsafe paths: {', '.join(dedup_blocked)}",
        )

    if len(touched) > active_policy.max_files_changed:
        return PathSafetyResult(
            allowed=False,
            touched_files=touched,
            reason=(
                f"Patch touches {len(touched)} files, exceeding max_files_changed="
                f"{active_policy.max_files_changed}."
            ),
        )

    return PathSafetyResult(
        allowed=True,
        touched_files=touched,
    )


@dataclass
class SpendBudgetGuard:
    """Tracks cumulative token and USD spend against hard SafetyPolicy ceilings."""

    max_cost_usd: float = 0.50
    max_total_tokens: int = 100_000
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0

    def __post_init__(self) -> None:
        if self.max_cost_usd < 0.0:
            raise ValueError(f"max_cost_usd must be >= 0, got {self.max_cost_usd}")
        if self.max_total_tokens < 0:
            raise ValueError(f"max_total_tokens must be >= 0, got {self.max_total_tokens}")

    @property
    def total_tokens(self) -> int:
        """Cumulative prompt + completion tokens consumed."""
        return self.prompt_tokens + self.completion_tokens

    def record_usage(
        self,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cost_usd: float = 0.0,
        raise_on_exceed: bool = True,
    ) -> bool:
        """Record model usage and return True if within budget (or raise BudgetExceededError)."""
        if prompt_tokens < 0 or completion_tokens < 0 or cost_usd < 0.0:
            raise ValueError("Usage increments must be non-negative.")

        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        self.cost_usd += cost_usd

        within_budget = (
            self.cost_usd <= self.max_cost_usd
            and self.total_tokens <= self.max_total_tokens
        )
        if not within_budget and raise_on_exceed:
            raise BudgetExceededError(
                f"Spend budget exceeded: cost=${self.cost_usd:.4f} (cap=${self.max_cost_usd:.4f}), "
                f"tokens={self.total_tokens} (cap={self.max_total_tokens})."
            )
        return within_budget
