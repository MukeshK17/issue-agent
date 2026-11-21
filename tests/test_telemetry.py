"""Offline unit tests for agent/telemetry.py."""

from __future__ import annotations

import pytest

from agent.telemetry import (
    SessionTelemetry,
    TurnTelemetry,
    calculate_cost,
    normalize_model_name,
)


def test_normalize_model_name() -> None:
    assert normalize_model_name("  Claude-3-5-Sonnet  ") == "claude-3-5-sonnet"
    assert normalize_model_name("GPT-4O") == "gpt-4o"


def test_calculate_cost_known_models() -> None:
    # 1,000 prompt tokens and 500 completion tokens on Claude 3.5 Sonnet
    # Prompt: 1000/1M * 3.00 = 0.003
    # Completion: 500/1M * 15.00 = 0.0075
    # Total: 0.0105
    cost = calculate_cost("claude-3-5-sonnet", 1000, 500)
    assert pytest.approx(cost, rel=1e-4) == 0.0105

    # Local model is free
    local_cost = calculate_cost("local", 50000, 10000)
    assert local_cost == 0.0

    # Ollama is free
    ollama_cost = calculate_cost("ollama/llama3", 10000, 2000)
    assert ollama_cost == 0.0


def test_calculate_cost_unknown_fallback() -> None:
    cost = calculate_cost("unknown-model-xyz", 1000, 1000)
    assert cost == 0.0


def test_turn_telemetry_serialization() -> None:
    turn = TurnTelemetry(
        turn_index=1,
        model="gpt-4o",
        prompt_tokens=100,
        completion_tokens=50,
        latency_ms=250.5,
        cost_usd=0.00075,
    )
    d = turn.to_dict()
    assert d["turn_index"] == 1
    assert d["model"] == "gpt-4o"
    assert d["prompt_tokens"] == 100
    assert d["completion_tokens"] == 50
    assert d["latency_ms"] == 250.5
    assert d["cost_usd"] == 0.00075
    assert "timestamp" in d


def test_session_telemetry_aggregation() -> None:
    session = SessionTelemetry(session_id="task-pr-101")
    assert session.total_tokens == 0
    assert session.total_cost_usd == 0.0

    # Turn 1
    t1 = session.record_turn("gpt-4o", prompt_tokens=1000, completion_tokens=200, latency_ms=400.0)
    assert t1.turn_index == 1
    assert len(session.turns) == 1

    # Turn 2
    t2 = session.record_turn("gpt-4o", prompt_tokens=1200, completion_tokens=300, latency_ms=500.0)
    assert t2.turn_index == 2
    assert len(session.turns) == 2

    assert session.total_prompt_tokens == 2200
    assert session.total_completion_tokens == 500
    assert session.total_tokens == 2700
    assert session.total_latency_ms == 900.0
    assert session.total_cost_usd > 0.0

    serialized = session.to_dict()
    assert serialized["session_id"] == "task-pr-101"
    assert serialized["total_turns"] == 2
    assert serialized["total_tokens"] == 2700
    assert len(serialized["turns"]) == 2
