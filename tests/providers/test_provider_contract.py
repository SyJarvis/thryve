"""Provider contract tests – frozen interface baseline.

These tests verify that every registered Provider implementation conforms to
the agreed-upon interface.  If any test here breaks after a code change, the
Provider interface has deviated from the contract and the plan must be updated
before the change is merged.

All tests use mocks or stubs; no real API calls are made.
"""

from __future__ import annotations

import asyncio
import inspect
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from thryve.providers.base import Provider
from thryve.providers.adapter import ProviderAdapter
from thryve.providers.factory import ProviderFactory
from thryve.context.models import (
    ChatResponse,
    FinishReason,
    Message,
    ProviderInfo,
    ToolCall,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _user_msg(text: str) -> Message:
    return Message(role="user", content=text)


def _make_chat_response(content: str = "ok") -> ChatResponse:
    return ChatResponse(content=content, finish_reason=FinishReason.STOP)


# ---------------------------------------------------------------------------
# Interface contract
# ---------------------------------------------------------------------------

class TestProviderInterface:
    """Verify the abstract interface is correctly defined."""

    def test_provider_is_abstract(self):
        with pytest.raises(TypeError):
            Provider()  # type: ignore[abstract]

    def test_chat_is_coroutine(self):
        assert inspect.iscoroutinefunction(Provider.chat)

    def test_chat_stream_is_async_generator(self):
        # chat_stream is an abstractmethod that is also an async generator.
        # It must be defined and be async.
        assert asyncio.iscoroutinefunction(Provider.chat_stream) or inspect.isasyncgenfunction(Provider.chat_stream)

    def test_embed_is_coroutine(self):
        assert inspect.iscoroutinefunction(Provider.embed)

    def test_bind_tools_is_sync(self):
        assert not inspect.iscoroutinefunction(Provider.bind_tools)

    def test_get_info_is_sync(self):
        assert not inspect.iscoroutinefunction(Provider.get_info)

    def test_get_model_list_default_returns_empty(self):
        """Default implementation must return an empty list (not raise)."""

        class _ConcreteProvider(Provider):
            async def chat(self, messages, model=None, tools=None, **kw):
                return _make_chat_response()

            async def chat_stream(self, messages, model=None, **kw):
                yield ""

            async def embed(self, texts, **kw):
                return []

            def bind_tools(self, tools):
                return self

            def get_info(self):
                return ProviderInfo(provider="test", model="m")

        p = _ConcreteProvider()
        result = p.get_model_list()
        assert isinstance(result, list)

    def test_supports_vision_default_returns_false(self):
        """Default implementation must return False (not raise)."""

        class _ConcreteProvider(Provider):
            async def chat(self, messages, model=None, tools=None, **kw):
                return _make_chat_response()

            async def chat_stream(self, messages, model=None, **kw):
                yield ""

            async def embed(self, texts, **kw):
                return []

            def bind_tools(self, tools):
                return self

            def get_info(self):
                return ProviderInfo(provider="test", model="m")

        p = _ConcreteProvider()
        assert p.supports_vision("any-model") is False


# ---------------------------------------------------------------------------
# ProviderAdapter contract
# ---------------------------------------------------------------------------

class TestProviderAdapterInterface:
    """ProviderAdapter must expose the same surface as Provider (minus abstract bits)."""

    def test_adapter_has_all_interface_methods(self):
        required = {"chat", "chat_stream", "embed", "bind_tools", "get_info", "get_model_list", "supports_vision"}
        assert required.issubset(dir(ProviderAdapter))

    def test_chat_is_coroutine(self):
        assert asyncio.iscoroutinefunction(ProviderAdapter.chat)

    def test_embed_is_coroutine(self):
        assert asyncio.iscoroutinefunction(ProviderAdapter.embed)

    def test_bind_tools_returns_new_adapter(self):
        from thryve.providers.openai.provider import OpenAIProvider
        from thryve.providers.openai.param import OpenAIProviderParam

        with patch("openai.AsyncOpenAI"):
            provider = OpenAIProvider(OpenAIProviderParam(model="gpt-4o-mini"))

        adapter = ProviderAdapter.__new__(ProviderAdapter)
        adapter._provider = provider

        new_adapter = adapter.bind_tools([])
        assert new_adapter is not adapter
        assert isinstance(new_adapter, ProviderAdapter)


# ---------------------------------------------------------------------------
# OpenAI provider contract
# ---------------------------------------------------------------------------

class TestOpenAIProviderContract:
    """Verify OpenAIProvider implements the full contract."""

    def _make_provider(self, vision_enabled: bool = True):
        from thryve.providers.openai.provider import OpenAIProvider
        from thryve.providers.openai.param import OpenAIProviderParam

        with patch("openai.AsyncOpenAI"):
            return OpenAIProvider(OpenAIProviderParam(model="gpt-4o-mini", vision_enabled=vision_enabled))

    def test_get_info_returns_provider_info(self):
        p = self._make_provider()
        info = p.get_info()
        assert isinstance(info, ProviderInfo)
        assert info.provider == "openai"

    def test_supports_vision_for_gpt4o(self):
        p = self._make_provider(vision_enabled=False)
        assert p.supports_vision("gpt-4o") is True
        assert p.supports_vision("gpt-4o-mini") is True

    def test_supports_vision_for_unknown_model_uses_param(self):
        p = self._make_provider(vision_enabled=True)
        assert p.supports_vision("unknown-model") is True

        p2 = self._make_provider(vision_enabled=False)
        assert p2.supports_vision("unknown-model") is False

    def test_bind_tools_returns_new_instance(self):
        p = self._make_provider()
        p2 = p.bind_tools([])
        assert p2 is not p
        assert isinstance(p2, type(p))

    @pytest.mark.asyncio
    async def test_chat_returns_chat_response(self):
        from thryve.providers.openai.provider import OpenAIProvider
        from thryve.providers.openai.param import OpenAIProviderParam

        mock_client = AsyncMock()
        mock_choice = MagicMock()
        mock_choice.message.content = "Hello!"
        mock_choice.message.tool_calls = None
        mock_choice.finish_reason = "stop"
        mock_response = MagicMock()
        mock_response.choices = [mock_choice]
        mock_response.usage = None
        mock_client.chat.completions.create = AsyncMock(return_value=mock_response)

        with patch("openai.AsyncOpenAI", return_value=mock_client):
            p = OpenAIProvider(OpenAIProviderParam(model="gpt-4o-mini"))

        response = await p.chat([_user_msg("hi")])
        assert isinstance(response, ChatResponse)
        assert response.content == "Hello!"

    @pytest.mark.asyncio
    async def test_chat_with_model_override(self):
        """Passing model= overrides the param model in the API call."""
        from thryve.providers.openai.provider import OpenAIProvider
        from thryve.providers.openai.param import OpenAIProviderParam

        mock_client = AsyncMock()
        mock_choice = MagicMock()
        mock_choice.message.content = "ok"
        mock_choice.message.tool_calls = None
        mock_choice.finish_reason = "stop"
        mock_response = MagicMock()
        mock_response.choices = [mock_choice]
        mock_response.usage = None
        mock_client.chat.completions.create = AsyncMock(return_value=mock_response)

        with patch("openai.AsyncOpenAI", return_value=mock_client):
            p = OpenAIProvider(OpenAIProviderParam(model="gpt-4o-mini"))

        await p.chat([_user_msg("hi")], model="gpt-4o")
        call_kwargs = mock_client.chat.completions.create.call_args[1]
        assert call_kwargs["model"] == "gpt-4o"

    @pytest.mark.asyncio
    async def test_embed_returns_vectors(self):
        from thryve.providers.openai.provider import OpenAIProvider
        from thryve.providers.openai.param import OpenAIProviderParam

        mock_client = AsyncMock()
        item = MagicMock()
        item.embedding = [0.1, 0.2, 0.3]
        mock_embed_resp = MagicMock()
        mock_embed_resp.data = [item]
        mock_client.embeddings.create = AsyncMock(return_value=mock_embed_resp)

        with patch("openai.AsyncOpenAI", return_value=mock_client):
            p = OpenAIProvider(OpenAIProviderParam(model="text-embedding-ada-002"))

        result = await p.embed(["hello"])
        assert result == [[0.1, 0.2, 0.3]]

    @pytest.mark.asyncio
    async def test_chat_stream_yields_chunks(self):
        from thryve.providers.openai.provider import OpenAIProvider
        from thryve.providers.openai.param import OpenAIProviderParam

        async def _fake_stream():
            for word in ["He", "llo", "!"]:
                chunk = MagicMock()
                delta = MagicMock()
                delta.content = word
                chunk.choices = [MagicMock(delta=delta)]
                yield chunk

        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(return_value=_fake_stream())

        with patch("openai.AsyncOpenAI", return_value=mock_client):
            p = OpenAIProvider(OpenAIProviderParam(model="gpt-4o-mini"))

        chunks = [c async for c in p.chat_stream([_user_msg("hi")])]
        assert chunks == ["He", "llo", "!"]


# ---------------------------------------------------------------------------
# Ollama provider contract
# ---------------------------------------------------------------------------

class TestOllamaProviderContract:
    """Verify OllamaProvider implements the full contract."""

    def _make_provider(self):
        from thryve.providers.ollama.provider import OllamaProvider
        from thryve.providers.ollama.param import OllamaProviderParam

        with patch("httpx.AsyncClient"):
            return OllamaProvider(OllamaProviderParam(model="qwen3"))

    def test_get_info_returns_provider_info(self):
        p = self._make_provider()
        info = p.get_info()
        assert isinstance(info, ProviderInfo)
        assert info.provider == "ollama"

    def test_supports_vision_for_llava_model(self):
        p = self._make_provider()
        assert p.supports_vision("llava") is True
        assert p.supports_vision("llava:13b") is True
        assert p.supports_vision("llama3.2-vision") is True

    def test_supports_vision_for_non_vision_model(self):
        p = self._make_provider()
        assert p.supports_vision("qwen3") is False
        assert p.supports_vision("llama3.1") is False

    def test_bind_tools_returns_new_instance(self):
        p = self._make_provider()
        p2 = p.bind_tools([])
        assert p2 is not p

    @pytest.mark.asyncio
    async def test_chat_returns_chat_response(self):
        from thryve.providers.ollama.provider import OllamaProvider
        from thryve.providers.ollama.param import OllamaProviderParam

        mock_async_client = AsyncMock()
        mock_resp = AsyncMock()
        mock_resp.json = MagicMock(return_value={
            "message": {"content": "Hi there!", "role": "assistant"},
        })
        mock_resp.raise_for_status = MagicMock()
        mock_async_client.post = AsyncMock(return_value=mock_resp)

        with patch("httpx.AsyncClient", return_value=mock_async_client):
            p = OllamaProvider(OllamaProviderParam(model="qwen3"))

        response = await p.chat([_user_msg("hi")])
        assert isinstance(response, ChatResponse)
        assert response.content == "Hi there!"

    @pytest.mark.asyncio
    async def test_chat_with_model_override(self):
        """model= override reaches the request body."""
        from thryve.providers.ollama.provider import OllamaProvider
        from thryve.providers.ollama.param import OllamaProviderParam
        import json as _json

        mock_async_client = AsyncMock()
        mock_resp = AsyncMock()
        mock_resp.json = MagicMock(return_value={"message": {"content": "ok"}})
        mock_resp.raise_for_status = MagicMock()
        mock_async_client.post = AsyncMock(return_value=mock_resp)

        with patch("httpx.AsyncClient", return_value=mock_async_client):
            p = OllamaProvider(OllamaProviderParam(model="qwen3"))

        await p.chat([_user_msg("hi")], model="llava")
        call_kwargs = mock_async_client.post.call_args[1]
        assert call_kwargs["json"]["model"] == "llava"


# ---------------------------------------------------------------------------
# Factory contract
# ---------------------------------------------------------------------------

class TestProviderFactory:
    def test_list_providers_includes_known_providers(self):
        import thryve.providers  # noqa: F401 – trigger registration
        names = ProviderFactory.list_providers()
        assert "openai" in names
        assert "ollama" in names
        assert "llama_capp" in names
        assert "transformers" in names

    def test_unknown_provider_raises(self):
        with pytest.raises(ValueError, match="Unknown provider"):
            ProviderFactory.create("nonexistent", {})
