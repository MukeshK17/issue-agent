"""Unit tests for agent.safety path guardrails and spend budget ceilings."""

from __future__ import annotations

import pytest

from agent.safety import (
    BudgetExceededError,
    SafetyPolicy,
    SpendBudgetGuard,
    validate_diff_safety,
)


def test_validate_diff_safety_allows_normal_source_and_test_files() -> None:
    diff = (
        "--- a/src/app.py\n"
        "+++ b/src/app.py\n"
        "@@ -1 +1 @@\n"
        "-x = 1\n"
        "+x = 2\n"
        "--- a/tests/test_app.py\n"
        "+++ b/tests/test_app.py\n"
        "@@ -1 +1 @@\n"
        "-assert False\n"
        "+assert True\n"
    )
    res = validate_diff_safety(diff)
    assert res.allowed
    assert res.touched_files == ["src/app.py", "tests/test_app.py"]
    assert res.blocked_files == []


def test_validate_diff_safety_blocks_sensitive_and_traversal_paths() -> None:
    for sensitive in (
        ".github/workflows/ci.yml",
        ".env.production",
        "uv.lock",
        "pyproject.toml",
        "../outside.py",
        "/etc/passwd",
    ):
        diff = (
            f"--- a/{sensitive}\n"
            f"+++ b/{sensitive}\n"
            "@@ -1 +1 @@\n"
            "-a\n"
            "+b\n"
        )
        res = validate_diff_safety(diff)
        assert not res.allowed, f"Expected {sensitive} to be blocked"
        assert sensitive in res.blocked_files


def test_validate_diff_safety_allowlist_and_max_files() -> None:
    policy = SafetyPolicy(allowed_patterns=("src/*",), max_files_changed=1)
    two_files = (
        "--- a/src/a.py\n+++ b/src/a.py\n@@ -1 +1 @@\n-1\n+2\n"
        "--- a/src/b.py\n+++ b/src/b.py\n@@ -1 +1 @@\n-1\n+2\n"
    )
    res_count = validate_diff_safety(two_files, policy=policy)
    assert not res_count.allowed
    assert "max_files_changed=1" in (res_count.reason or "")

    outside_allow = "--- a/docs/readme.md\n+++ b/docs/readme.md\n@@ -1 +1 @@\n-a\n+b\n"
    res_allow = validate_diff_safety(outside_allow, policy=policy)
    assert not res_allow.allowed
    assert res_allow.blocked_files == ["docs/readme.md"]

    assert not validate_diff_safety("not a valid diff").allowed


def test_spend_budget_guard_tracks_tokens_and_cost() -> None:
    guard = SpendBudgetGuard(max_cost_usd=0.10, max_total_tokens=1000)
    assert guard.record_usage(prompt_tokens=300, completion_tokens=100, cost_usd=0.04)
    assert guard.total_tokens == 400

    assert not guard.record_usage(
        prompt_tokens=200,
        completion_tokens=100,
        cost_usd=0.08,
        raise_on_exceed=False,
    )

    with pytest.raises(BudgetExceededError, match="Spend budget exceeded"):
        guard.record_usage(prompt_tokens=10, cost_usd=0.01)

    with pytest.raises(ValueError, match="non-negative"):
        guard.record_usage(prompt_tokens=-1)
    with pytest.raises(ValueError, match="max_cost_usd"):
        SafetyPolicy(max_cost_usd=-0.5)
