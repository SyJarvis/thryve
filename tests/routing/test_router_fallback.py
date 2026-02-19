"""Tests for routing fallback, vision routing, and routing-off behaviour."""

from __future__ import annotations

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from thryve.config.schema import Config, ModelConfig, ProviderConfig, RoutingConfig, RoutingRule
from thryve.context.models import (
    ChatResponse,
    FinishReason,
    ImagePart,
    Message,
    TextPart,
)
from thryve.routing.router import ModelRouter


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _msg(text: str) -> Message:
    return Message(role="user", content=text)


def _image_msg() -> Message:
    return Message(
        role="user",
        content=[
            TextPart(text="What is in this image?"),
            ImagePart(data="https://example.com/img.png"),
        ],
    )


def _cfg(models: list[ModelConfig], rules: list[RoutingRule] | None = None) -> Config:
    return Config(
        routing=RoutingConfig(auto=True, rules=rules or []),
        providers={"p": ProviderConfig(base_url="", models=models)},
    )


# ---------------------------------------------------------------------------
# Vision routing
# ---------------------------------------------------------------------------

class TestVisionRouting:
    def test_image_message_selects_vision_model(self):
        models = [
            ModelConfig(id="text-model", level="high", vision=False),
            ModelConfig(id="vision-model", level="high", vision=True),
        ]
        router = ModelRouter(_cfg(models))
        decision = router.select_model([_image_msg()])
        assert decision.model_id == "vision-model"
        assert decision.rule_hit == "media:image"

    def test_image_message_with_no_vision_model_falls_back_to_any(self):
        models = [ModelConfig(id="text-only", level="medium", vision=False)]
        router = ModelRouter(_cfg(models))
        decision = router.select_model([_image_msg()])
        # Falls back gracefully to any available model
        assert decision.model_id == "text-only"

    def test_plain_text_message_does_not_trigger_vision_route(self):
        models = [
            ModelConfig(id="text-model", level="medium", vision=False),
            ModelConfig(id="vision-model", level="medium", vision=True),
        ]
        router = ModelRouter(_cfg(models))
        decision = router.select_model([_msg("hello")])
        assert decision.rule_hit != "media:image"

    def test_vision_fallbacks_are_populated(self):
        models = [
            ModelConfig(id="vlm-1", level="high", vision=True),
            ModelConfig(id="vlm-2", level="medium", vision=True),
        ]
        router = ModelRouter(_cfg(models))
        decision = router.select_model([_image_msg()])
        assert len(decision.fallbacks) == 1
        assert decision.fallbacks[0][1] == "vlm-2"


# ---------------------------------------------------------------------------
# Routing disabled (routing.auto = False)
# ---------------------------------------------------------------------------

class TestRoutingDisabled:
    def test_create_llm_fixed_model_when_routing_off(self):
        from thryve.llm import create_llm
        from thryve.providers.adapter import ProviderAdapter

        with patch("openai.AsyncOpenAI"):
            cfg = Config(
                routing=RoutingConfig(auto=False),
                providers={"openai": ProviderConfig(base_url="", api_key="test")},
            )
            llm = create_llm(cfg)

        assert isinstance(llm, ProviderAdapter)

    def test_create_llm_routing_adapter_when_routing_on(self):
        from thryve.llm import create_llm
        from thryve.routing.adapter import RoutingProviderAdapter

        cfg = Config(
            routing=RoutingConfig(auto=True),
            providers={"ollama": ProviderConfig(base_url="http://localhost:11434")},
        )
        llm = create_llm(cfg)
        assert isinstance(llm, RoutingProviderAdapter)


# ---------------------------------------------------------------------------
# Fallback chain
# ---------------------------------------------------------------------------

class TestFallbackChain:
    @pytest.mark.asyncio
    async def test_fallback_on_primary_failure(self):
        """When primary model fails, next in chain is tried."""
        from thryve.routing.adapter import RoutingProviderAdapter

        models = [
            ModelConfig(id="primary", level="medium"),
            ModelConfig(id="backup", level="medium"),
        ]
        cfg = _cfg(models)

        adapter = RoutingProviderAdapter(cfg)
        good_response = ChatResponse(content="ok", finish_reason=FinishReason.STOP)

        call_order: list[str] = []

        async def mock_chat_side_effect(messages, model=None, tools=None, **kw):
            call_order.append(model or "?")
            if model == "primary":
                raise RuntimeError("primary failed")
            return good_response

        with patch.object(
            adapter,
            "_get_adapter",
            side_effect=lambda provider, model_id: _make_mock_provider_adapter(
                model_id, mock_chat_side_effect
            ),
        ):
            response = await adapter.chat([_msg("hello")])

        assert response.content == "ok"
        assert "primary" in call_order
        assert "backup" in call_order

    @pytest.mark.asyncio
    async def test_all_fallbacks_fail_raises(self):
        """When all candidates fail, RuntimeError is raised."""
        from thryve.routing.adapter import RoutingProviderAdapter

        models = [ModelConfig(id="only-model", level="medium")]
        cfg = _cfg(models)
        adapter = RoutingProviderAdapter(cfg)

        async def always_fails(messages, model=None, tools=None, **kw):
            raise RuntimeError("boom")

        with patch.object(
            adapter,
            "_get_adapter",
            return_value=_make_mock_provider_adapter("only-model", always_fails),
        ):
            with pytest.raises(RuntimeError, match="All routing candidates failed"):
                await adapter.chat([_msg("hello")])

    @pytest.mark.asyncio
    async def test_routing_decision_is_stable_for_same_input(self):
        """Same messages produce the same routing decision."""
        models = [
            ModelConfig(id="m-low", level="low"),
            ModelConfig(id="m-medium", level="medium"),
            ModelConfig(id="m-high", level="high"),
        ]
        rules = [RoutingRule(keywords=["debug"], level="high", priority=10)]
        cfg = Config(
            routing=RoutingConfig(auto=True, rules=rules),
            providers={"p": ProviderConfig(base_url="", models=models)},
        )
        router = ModelRouter(cfg)
        msgs = [_msg("debug this function")]
        d1 = router.select_model(msgs)
        d2 = router.select_model(msgs)
        assert d1.provider == d2.provider
        assert d1.model_id == d2.model_id

    def test_no_models_in_config_falls_back_to_default(self):
        """Router should not crash when no models are declared."""
        cfg = Config(
            routing=RoutingConfig(auto=True, rules=[]),
            providers={},
        )
        router = ModelRouter(cfg)
        decision = router.select_model([_msg("hello")])
        assert decision.model_id  # some default must be returned


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_mock_provider_adapter(model_id: str, chat_side_effect):
    mock = MagicMock()
    mock.chat = AsyncMock(side_effect=chat_side_effect)

    async def _stream(*a, **kw):
        yield "chunk"

    mock.chat_stream = _stream
    return mock
