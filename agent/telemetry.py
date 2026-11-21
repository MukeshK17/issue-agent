"""Token usage, latency, and cost telemetry tracking for multi-turn agent runs."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

# Pricing table: (prompt_cost_per_million, completion_cost_per_million) in USD
DEFAULT_MODEL_PRICING: dict[str, tuple[float, float]] = {
    # Anthropic
    "claude-3-5-sonnet": (3.00, 15.00),
    "claude-3-5-sonnet-20241022": (3.00, 15.00),
    "claude-3-opus": (15.00, 75.00),
    "claude-3-haiku": (0.25, 1.25),
    # OpenAI
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-2024-08-06": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    # Google
    "gemini-1.5-pro": (3.50, 10.50),
    "gemini-1.5-pro-latest": (3.50, 10.50),
    "gemini-1.5-flash": (0.075, 0.30),
    # Local open-source (free)
    "local": (0.0, 0.0),
    "ollama": (0.0, 0.0),
    "vllm": (0.0, 0.0),
}


def normalize_model_name(model: str) -> str:
    """Normalize model identifier for lookup in pricing tables."""
    return model.strip().lower()


def calculate_cost(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    pricing_table: dict[str, tuple[float, float]] | None = None,
) -> float:
    """Calculate estimated dollar cost (USD) for a request.

    Args:
        model: Model name/identifier.
        prompt_tokens: Number of prompt tokens processed.
        completion_tokens: Number of completion tokens generated.
        pricing_table: Optional custom model pricing table.

    Returns:
        Estimated cost in US dollars, rounded to 6 decimal places.
    """
    table = pricing_table or DEFAULT_MODEL_PRICING
    norm_name = normalize_model_name(model)

    rates = table.get(norm_name)
    if rates is None:
        # Check prefix match (e.g. gpt-4o-mini-2024-07-18 -> gpt-4o-mini)
        for key, val in table.items():
            if norm_name.startswith(key):
                rates = val
                break

    if rates is None:
        rates = (0.0, 0.0)

    prompt_rate, completion_rate = rates
    cost = (prompt_tokens / 1_000_000.0) * prompt_rate + (
        completion_tokens / 1_000_000.0
    ) * completion_rate
    return round(cost, 6)


@dataclass
class TurnTelemetry:
    """Telemetry record for an individual LLM turn or tool cycle."""

    turn_index: int
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    cost_usd: float
    timestamp: str = field(
        default_factory=lambda: datetime.now(UTC).isoformat()
    )

    def to_dict(self) -> dict[str, Any]:
        """Serialize turn telemetry to a dictionary."""
        return asdict(self)


@dataclass
class SessionTelemetry:
    """Aggregated multi-turn session telemetry tracker."""

    session_id: str
    turns: list[TurnTelemetry] = field(default_factory=list)

    def record_turn(
        self,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        latency_ms: float,
        pricing_table: dict[str, tuple[float, float]] | None = None,
    ) -> TurnTelemetry:
        """Record an execution turn and compute incremental metrics."""
        turn_idx = len(self.turns) + 1
        cost = calculate_cost(
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            pricing_table=pricing_table,
        )
        record = TurnTelemetry(
            turn_index=turn_idx,
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
            cost_usd=cost,
        )
        self.turns.append(record)
        return record

    @property
    def total_prompt_tokens(self) -> int:
        return sum(t.prompt_tokens for t in self.turns)

    @property
    def total_completion_tokens(self) -> int:
        return sum(t.completion_tokens for t in self.turns)

    @property
    def total_tokens(self) -> int:
        return self.total_prompt_tokens + self.total_completion_tokens

    @property
    def total_cost_usd(self) -> float:
        return round(sum(t.cost_usd for t in self.turns), 6)

    @property
    def total_latency_ms(self) -> float:
        return round(sum(t.latency_ms for t in self.turns), 2)

    def to_dict(self) -> dict[str, Any]:
        """Serialize entire session telemetry to structured JSON dictionary."""
        return {
            "session_id": self.session_id,
            "total_turns": len(self.turns),
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "total_tokens": self.total_tokens,
            "total_cost_usd": self.total_cost_usd,
            "total_latency_ms": self.total_latency_ms,
            "turns": [t.to_dict() for t in self.turns],
        }
