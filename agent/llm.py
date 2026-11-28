"""Unified LLM provider interface and client abstractions.

Provides protocol definitions for chat models, structured message formats,
token/cost estimation, and deterministic mock providers for hermetic testing.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from agent.telemetry import calculate_cost


@dataclass(frozen=True)
class ChatMessage:
    """A single chat turn in an LLM conversation."""

    role: str  # "system", "user", "assistant"
    content: str

    def to_dict(self) -> dict[str, str]:
        """Convert to standard API payload dictionary."""
        return {"role": self.role, "content": self.content}


@dataclass(frozen=True)
class LLMResponse:
    """Result of an LLM generation with usage telemetry."""

    content: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    model: str


@runtime_checkable
class LLMProvider(Protocol):
    """Protocol for LLM chat and completion providers."""

    def complete(
        self,
        messages: list[ChatMessage],
        temperature: float = 0.0,
        max_tokens: int = 4096,
        **kwargs: Any,
    ) -> LLMResponse:
        """Execute chat completion and return response with token telemetry."""
        ...


class MockLLMProvider:
    """Deterministic mock provider for offline testing and benchmark simulation."""

    def __init__(
        self,
        responses: list[str] | None = None,
        default_response: str = "Mock assistant response",
        model: str = "mock-model",
        response_fn: Callable[[list[ChatMessage]], str] | None = None,
    ) -> None:
        self.responses = list(responses or [])
        self.default_response = default_response
        self.model = model
        self.response_fn = response_fn
        self.history: list[list[ChatMessage]] = []

    def complete(
        self,
        messages: list[ChatMessage],
        temperature: float = 0.0,
        max_tokens: int = 4096,
        **kwargs: Any,
    ) -> LLMResponse:
        """Return canned or synthesized response without external network calls."""
        self.history.append(list(messages))

        if self.response_fn is not None:
            text = self.response_fn(messages)
        elif self.responses:
            text = self.responses.pop(0)
        else:
            text = self.default_response

        # Rough token approximation for mock: 1 token per 4 chars
        prompt_len = sum(len(m.content) for m in messages)
        p_tokens = max(1, prompt_len // 4)
        c_tokens = max(1, len(text) // 4)
        cost = calculate_cost(self.model, p_tokens, c_tokens)

        return LLMResponse(
            content=text,
            prompt_tokens=p_tokens,
            completion_tokens=c_tokens,
            cost_usd=cost,
            model=self.model,
        )


class OpenAICompatibleProvider:
    """Provider wrapper for OpenAI-compatible REST API endpoints."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1",
        timeout: int = 60,
    ) -> None:
        self.model = model
        self._api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def __repr__(self) -> str:
        # Never leak API key in repr or logs
        return f"OpenAICompatibleProvider(model='{self.model}', base_url='{self.base_url}')"

    def complete(
        self,
        messages: list[ChatMessage],
        temperature: float = 0.0,
        max_tokens: int = 4096,
        **kwargs: Any,
    ) -> LLMResponse:
        """Call the completions endpoint and return parsed LLMResponse."""
        import requests

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
        }
        payload = {
            "model": self.model,
            "messages": [m.to_dict() for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
            **kwargs,
        }

        resp = requests.post(
            f"{self.base_url}/chat/completions",
            json=payload,
            headers=headers,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()

        choice = data["choices"][0]
        content = choice["message"]["content"] or ""
        usage = data.get("usage", {})
        p_tokens = usage.get("prompt_tokens", 0)
        c_tokens = usage.get("completion_tokens", 0)
        cost = calculate_cost(self.model, p_tokens, c_tokens)

        return LLMResponse(
            content=content,
            prompt_tokens=p_tokens,
            completion_tokens=c_tokens,
            cost_usd=cost,
            model=self.model,
        )
