"""Unit tests for agent/llm.py."""

from unittest.mock import MagicMock, patch

import pytest
import requests

from agent.llm import (
    ChatMessage,
    LLMProvider,
    LLMResponse,
    MockLLMProvider,
    OllamaProvider,
    OpenAICompatibleProvider,
    create_llm_provider,
)


def test_protocol_conformance() -> None:
    mock_p = MockLLMProvider()
    assert isinstance(mock_p, LLMProvider)

    api_p = OpenAICompatibleProvider()
    assert isinstance(api_p, LLMProvider)


def test_chat_message_serialization() -> None:
    msg = ChatMessage(role="user", content="Hello world")
    assert msg.to_dict() == {"role": "user", "content": "Hello world"}


def test_mock_llm_provider_default_and_history() -> None:
    provider = MockLLMProvider(default_response="Default reply", model="mock-model")
    messages = [ChatMessage(role="user", content="Test prompt")]

    resp = provider.complete(messages)
    assert isinstance(resp, LLMResponse)
    assert resp.content == "Default reply"
    assert resp.prompt_tokens > 0
    assert resp.completion_tokens > 0
    assert resp.model == "mock-model"
    assert len(provider.history) == 1
    assert provider.history[0] == messages


def test_mock_llm_provider_queue() -> None:
    provider = MockLLMProvider(responses=["First answer", "Second answer"])
    resp1 = provider.complete([ChatMessage(role="user", content="1")])
    assert resp1.content == "First answer"
    resp2 = provider.complete([ChatMessage(role="user", content="2")])
    assert resp2.content == "Second answer"
    resp3 = provider.complete([ChatMessage(role="user", content="3")])
    assert resp3.content == "Mock assistant response"


def test_mock_llm_provider_response_fn() -> None:
    provider = MockLLMProvider(response_fn=lambda msgs: f"Echo: {msgs[-1].content}")
    resp = provider.complete([ChatMessage(role="user", content="Ping")])
    assert resp.content == "Echo: Ping"


def test_openai_compatible_provider_security_repr() -> None:
    provider = OpenAICompatibleProvider(api_key="super-secret-key-12345")
    repr_str = repr(provider)
    assert "super-secret-key-12345" not in repr_str
    assert "gpt-4o-mini" in repr_str


def test_openai_compatible_provider_mocked_http() -> None:
    mock_resp = MagicMock(spec=requests.Response)
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "choices": [{"message": {"content": "Generated code solution"}}],
        "usage": {"prompt_tokens": 150, "completion_tokens": 40},
    }

    with patch("requests.post", return_value=mock_resp) as mock_post:
        provider = OpenAICompatibleProvider(
            model="gpt-4o-mini",
            api_key="test-key",
            base_url="https://api.openai.com/v1",
        )
        messages = [
            ChatMessage(role="system", content="You are a helpful coder."),
            ChatMessage(role="user", content="Fix the bug."),
        ]
        res = provider.complete(messages, temperature=0.2)

        mock_post.assert_called_once()
        _, kwargs = mock_post.call_args
        assert kwargs["headers"]["Authorization"] == "Bearer test-key"
        assert kwargs["json"]["model"] == "gpt-4o-mini"
        assert kwargs["json"]["temperature"] == 0.2

        assert res.content == "Generated code solution"
        assert res.prompt_tokens == 150
        assert res.completion_tokens == 40
        assert res.cost_usd > 0.0
        assert res.model == "gpt-4o-mini"


def test_ollama_provider_and_factory() -> None:
    ollama = create_llm_provider("ollama", model="llama3.2")
    assert isinstance(ollama, OllamaProvider)
    assert ollama.model == "llama3.2"
    assert ollama.base_url == "http://localhost:11434/v1"

    openai_p = create_llm_provider("openai", model="gpt-4o")
    assert isinstance(openai_p, OpenAICompatibleProvider)
    assert openai_p.model == "gpt-4o"

    mock_p = create_llm_provider("mock")
    assert isinstance(mock_p, MockLLMProvider)

    with pytest.raises(ValueError, match="Unsupported LLM provider"):
        create_llm_provider("unknown_backend")
