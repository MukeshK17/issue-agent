"""Unified LLM provider interface and client abstractions.

Provides protocol definitions for chat models, structured message formats,
token/cost estimation, and deterministic mock providers for hermetic testing.
"""

from __future__ import annotations

import json
import os
import time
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
        max_tokens: int = 8192,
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
        max_tokens: int = 8192,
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
        timeout: int = 180,
        max_retries: int = 2,
        stream: bool | None = None,
        min_interval_s: float | None = None,
        fallback_models: list[str] | None = None,
    ) -> None:
        self.model = model
        self.fallback_models: list[str] = [
            m for m in dict.fromkeys(fallback_models or []) if m and m != model
        ]
        self._api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self.stream = (
            stream
            if stream is not None
            else os.environ.get("OPENAI_STREAM", "").strip().lower() in {"1", "true", "yes"}
        )
        self.min_interval_s = (
            min_interval_s
            if min_interval_s is not None
            else float(os.environ.get("OPENAI_MIN_INTERVAL_S", "0") or 0.0)
        )
        self._last_request_ts: float = 0.0

    def __repr__(self) -> str:
        # Never leak API key in repr or logs
        return f"OpenAICompatibleProvider(model='{self.model}', base_url='{self.base_url}')"

    def _pace_request(self) -> None:
        if self.min_interval_s <= 0 or self._last_request_ts <= 0:
            return
        elapsed = time.monotonic() - self._last_request_ts
        if elapsed < self.min_interval_s:
            time.sleep(self.min_interval_s - elapsed)

    @staticmethod
    def _parse_sse_response(resp: Any) -> tuple[str, dict[str, Any]]:
        content_parts: list[str] = []
        usage: dict[str, Any] = {}
        for raw_line in resp.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            line = raw_line.strip()
            if not line.startswith("data:"):
                continue
            payload_str = line[5:].strip()
            if payload_str == "[DONE]":
                break
            try:
                chunk = json.loads(payload_str)
            except ValueError:
                continue
            if isinstance(chunk.get("usage"), dict):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                piece = delta.get("content")
                if piece:
                    content_parts.append(piece)
        return "".join(content_parts), usage

    def complete(
        self,
        messages: list[ChatMessage],
        temperature: float = 0.0,
        max_tokens: int = 8192,
        **kwargs: Any,
    ) -> LLMResponse:
        """Call the completions endpoint and return parsed LLMResponse."""
        import requests

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
        }
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [m.to_dict() for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
            **kwargs,
        }
        if self.stream:
            payload["stream"] = True
            payload.setdefault("stream_options", {"include_usage": True})

        candidate_models = [self.model, *self.fallback_models]
        retryable_statuses = {429, 500, 502, 503, 504}
        last_exc: Exception | None = None

        for model_idx, active_model in enumerate(candidate_models):
            request_payload = {**payload, "model": active_model}
            has_fallback = model_idx + 1 < len(candidate_models)
            for attempt in range(self.max_retries + 1):
                try:
                    self._pace_request()
                    post_kwargs: dict[str, Any] = {
                        "json": request_payload,
                        "headers": headers,
                        "timeout": self.timeout,
                    }
                    if self.stream:
                        post_kwargs["stream"] = True
                    resp = requests.post(
                        f"{self.base_url}/chat/completions",
                        **post_kwargs,
                    )
                    if (
                        resp.status_code == 400
                        and self.stream
                        and "stream_options" in request_payload
                        and "stream_options" not in kwargs
                    ):
                        request_payload = {
                            k: v for k, v in request_payload.items() if k != "stream_options"
                        }
                        post_kwargs["json"] = request_payload
                        resp = requests.post(
                            f"{self.base_url}/chat/completions",
                            **post_kwargs,
                        )
                    self._last_request_ts = time.monotonic()
                    if resp.status_code in retryable_statuses:
                        if attempt < self.max_retries:
                            delay = float(min(30, 2 * (attempt + 1)))
                            if resp.status_code == 429:
                                retry_after = resp.headers.get("Retry-After")
                                if retry_after is not None:
                                    try:
                                        delay = min(60.0, max(1.0, float(retry_after)))
                                    except ValueError:
                                        delay = float(min(60, 10 * (2**attempt)))
                                else:
                                    delay = float(min(60, 10 * (2**attempt)))
                            time.sleep(delay)
                            continue
                        if has_fallback:
                            break
                    resp.raise_for_status()
                    if self.stream:
                        content, usage = self._parse_sse_response(resp)
                    else:
                        data = resp.json()
                        choice = data["choices"][0]
                        content = choice.get("message", {}).get("content") or ""
                        usage = data.get("usage", {})
                    p_tokens = usage.get("prompt_tokens", 0)
                    c_tokens = usage.get("completion_tokens", 0)
                    cost = calculate_cost(active_model, p_tokens, c_tokens)
                    return LLMResponse(
                        content=content,
                        prompt_tokens=p_tokens,
                        completion_tokens=c_tokens,
                        cost_usd=cost,
                        model=active_model,
                    )
                except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
                    self._last_request_ts = time.monotonic()
                    last_exc = exc
                    if attempt < self.max_retries:
                        time.sleep(2 * (attempt + 1))
                        continue
                    if has_fallback:
                        break
                    raise

        assert last_exc is not None
        raise last_exc


class OllamaProvider(OpenAICompatibleProvider):
    """Local Ollama provider using Ollama's OpenAI-compatible chat endpoint."""

    def __init__(
        self,
        model: str = "qwen2.5-coder:7b",
        base_url: str | None = None,
        timeout: int = 300,
        max_retries: int = 2,
    ) -> None:
        resolved_url = base_url or os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        super().__init__(
            model=model,
            api_key="ollama",
            base_url=resolved_url,
            timeout=timeout,
            max_retries=max_retries,
        )


def create_llm_provider(
    provider: str = "mock",
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    timeout: int | None = None,
    max_retries: int | None = None,
    stream: bool | None = None,
    min_interval_s: float | None = None,
    fallback_models: list[str] | None = None,
) -> LLMProvider:
    """Factory creating an LLMProvider from CLI/config provider name."""
    name = provider.strip().lower()
    if name == "mock":
        return MockLLMProvider(model=model or "mock-model")
    if name == "ollama":
        return OllamaProvider(
            model=model or "qwen2.5-coder:7b",
            base_url=base_url,
            timeout=timeout if timeout is not None else 300,
            max_retries=max_retries if max_retries is not None else 2,
        )
    if name == "openai":
        return OpenAICompatibleProvider(
            model=model or "gpt-4o-mini",
            api_key=api_key,
            base_url=base_url or "https://api.openai.com/v1",
            timeout=timeout if timeout is not None else 180,
            max_retries=max_retries if max_retries is not None else 2,
            stream=stream,
            min_interval_s=min_interval_s,
            fallback_models=fallback_models,
        )
    raise ValueError(f"Unsupported LLM provider '{provider}'. Expected mock, ollama, or openai.")
