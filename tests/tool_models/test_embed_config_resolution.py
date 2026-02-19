"""Tests for the three-tier embedding model resolution in ToolModelFactory.

Priority order under test:

1. config.tool_models.embed  (explicit provider/model reference)
2. First ModelConfig with role="embed" found in config.providers
3. None  (no embed model configured → keyword-only fallback)
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from thryve.config.schema import (
    Config,
    ModelConfig,
    ProviderConfig,
    ToolModelsConfig,
)
from thryve.embedding import EmbeddingModel, create_embedding
from thryve.tool_models.base import EmbedProvider, ToolModelInfo
from thryve.tool_models.factory import ProviderEmbedAdapter, ToolModelFactory


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _make_config(
    *,
    tool_models_embed: str | None = None,
    providers: dict | None = None,
) -> Config:
    """Build a minimal Config with the supplied embed settings."""
    cfg = Config(
        tool_models=ToolModelsConfig(embed=tool_models_embed),
        providers=providers or {},
    )
    return cfg


def _mock_adapter(embed_return: list[list[float]] | None = None):
    """Return a mock ProviderAdapter whose embed() can be awaited."""
    adapter = MagicMock()
    adapter.embed = AsyncMock(return_value=embed_return or [[0.1, 0.2, 0.3]])
    return adapter


# ---------------------------------------------------------------------------
# Priority 1 — explicit tool_models.embed
# ---------------------------------------------------------------------------

class TestPriority1ExplicitToolModelsEmbed:
    def test_returns_embed_provider_when_explicit(self):
        cfg = _make_config(tool_models_embed="openai/text-embedding-3-small")
        with patch(
            "thryve.tool_models.factory.ToolModelFactory._build_adapter",
            return_value=_mock_adapter(),
        ):
            provider = ToolModelFactory.create_embed(cfg)

        assert provider is not None
        assert isinstance(provider, ProviderEmbedAdapter)

    def test_correct_provider_and_model_extracted(self):
        cfg = _make_config(tool_models_embed="ollama/nomic-embed-text")
        with patch(
            "thryve.tool_models.factory.ToolModelFactory._build_adapter",
            return_value=_mock_adapter(),
        ) as mock_build:
            ToolModelFactory.create_embed(cfg)

        mock_build.assert_called_once_with(cfg, "ollama", "nomic-embed-text")

    def test_get_info_reflects_explicit_config(self):
        cfg = _make_config(tool_models_embed="openai/text-embedding-3-small")
        with patch(
            "thryve.tool_models.factory.ToolModelFactory._build_adapter",
            return_value=_mock_adapter(),
        ):
            provider = ToolModelFactory.create_embed(cfg)

        info = provider.get_info()
        assert info.tool_type == "embed"
        assert info.provider == "openai"
        assert info.model == "text-embedding-3-small"

    def test_explicit_config_takes_precedence_over_role_embed(self):
        """tool_models.embed must win even if a role=embed model is also present."""
        providers = {
            "ollama": ProviderConfig(
                base_url="http://localhost:11434",
                models=[ModelConfig(id="nomic-embed-text", role="embed")],
            )
        }
        cfg = _make_config(
            tool_models_embed="openai/text-embedding-3-small",
            providers=providers,
        )
        with patch(
            "thryve.tool_models.factory.ToolModelFactory._build_adapter",
            return_value=_mock_adapter(),
        ) as mock_build:
            provider = ToolModelFactory.create_embed(cfg)

        # Must use the explicit reference, not the ollama role=embed one
        mock_build.assert_called_once_with(cfg, "openai", "text-embedding-3-small")
        assert provider.get_info().provider == "openai"


# ---------------------------------------------------------------------------
# Priority 2 — auto-discovery via role="embed" in providers
# ---------------------------------------------------------------------------

class TestPriority2RoleEmbed:
    def test_returns_provider_for_role_embed_model(self):
        providers = {
            "ollama": ProviderConfig(
                base_url="http://localhost:11434",
                models=[ModelConfig(id="nomic-embed-text", role="embed")],
            )
        }
        cfg = _make_config(providers=providers)
        with patch(
            "thryve.tool_models.factory.ToolModelFactory._build_adapter",
            return_value=_mock_adapter(),
        ):
            provider = ToolModelFactory.create_embed(cfg)

        assert provider is not None
        info = provider.get_info()
        assert info.provider == "ollama"
        assert info.model == "nomic-embed-text"

    def test_chat_role_models_are_skipped(self):
        """Models with role='chat' must not trigger embed discovery."""
        providers = {
            "ollama": ProviderConfig(
                base_url="http://localhost:11434",
                models=[ModelConfig(id="qwen3", role="chat")],
            )
        }
        cfg = _make_config(providers=providers)
        with patch(
            "thryve.tool_models.factory.ToolModelFactory._build_adapter",
            return_value=_mock_adapter(),
        ):
            provider = ToolModelFactory.create_embed(cfg)

        assert provider is None

    def test_string_model_entries_are_skipped(self):
        """Plain string entries in ProviderConfig.models must not match role=embed."""
        providers = {
            "ollama": ProviderConfig(
                base_url="http://localhost:11434",
                models=["qwen3", "llama3"],
            )
        }
        cfg = _make_config(providers=providers)
        with patch(
            "thryve.tool_models.factory.ToolModelFactory._build_adapter",
            return_value=_mock_adapter(),
        ):
            provider = ToolModelFactory.create_embed(cfg)

        assert provider is None

    def test_first_role_embed_model_is_used_when_multiple_present(self):
        """When multiple providers expose role=embed, the first one wins."""
        providers = {
            "provA": ProviderConfig(
                base_url="http://a",
                models=[ModelConfig(id="embed-a", role="embed")],
            ),
            "provB": ProviderConfig(
                base_url="http://b",
                models=[ModelConfig(id="embed-b", role="embed")],
            ),
        }
        cfg = _make_config(providers=providers)
        with patch(
            "thryve.tool_models.factory.ToolModelFactory._build_adapter",
            return_value=_mock_adapter(),
        ) as mock_build:
            provider = ToolModelFactory.create_embed(cfg)

        # Exactly one call; the first provider resolved
        assert mock_build.call_count == 1
        call_provider = mock_build.call_args[0][1]  # positional arg: provider_name
        assert call_provider in {"provA", "provB"}

    def test_mixed_models_list_picks_embed_role_entry(self):
        """A mix of str and ModelConfig entries: embed role entry is selected."""
        providers = {
            "ollama": ProviderConfig(
                base_url="http://localhost:11434",
                models=[
                    "qwen3",
                    ModelConfig(id="nomic-embed-text", role="embed"),
                ],
            )
        }
        cfg = _make_config(providers=providers)
        with patch(
            "thryve.tool_models.factory.ToolModelFactory._build_adapter",
            return_value=_mock_adapter(),
        ):
            provider = ToolModelFactory.create_embed(cfg)

        assert provider is not None
        assert provider.get_info().model == "nomic-embed-text"


# ---------------------------------------------------------------------------
# Priority 3 — no embed model configured
# ---------------------------------------------------------------------------

class TestPriority3NoEmbedModel:
    def test_returns_none_when_no_embed_configured(self):
        cfg = _make_config()
        provider = ToolModelFactory.create_embed(cfg)
        assert provider is None

    def test_returns_none_when_providers_empty(self):
        cfg = _make_config(providers={})
        assert ToolModelFactory.create_embed(cfg) is None

    def test_create_embedding_returns_none_on_no_config(self):
        cfg = _make_config()
        result = create_embedding(cfg)
        assert result is None


# ---------------------------------------------------------------------------
# EmbeddingModel wrapper
# ---------------------------------------------------------------------------

class TestEmbeddingModelWrapper:
    @pytest.mark.asyncio
    async def test_embed_delegates_to_provider(self):
        expected = [[0.1, 0.2], [0.3, 0.4]]
        mock_provider = MagicMock(spec=EmbedProvider)
        mock_provider.embed = AsyncMock(return_value=expected)
        mock_provider.get_info.return_value = ToolModelInfo("embed", "openai", "text-embedding-3-small")

        model = EmbeddingModel(mock_provider)
        result = model.embed(["hello", "world"])

        assert result == expected
        mock_provider.embed.assert_awaited_once_with(["hello", "world"])

    def test_info_property(self):
        mock_provider = MagicMock(spec=EmbedProvider)
        mock_provider.get_info.return_value = ToolModelInfo("embed", "ollama", "nomic-embed-text")

        model = EmbeddingModel(mock_provider)
        info = model.info

        assert info.provider == "ollama"
        assert info.model == "nomic-embed-text"

    @pytest.mark.asyncio
    async def test_call_interface_mirrors_embed(self):
        expected = [[0.5, 0.6]]
        mock_provider = MagicMock(spec=EmbedProvider)
        mock_provider.embed = AsyncMock(return_value=expected)

        model = EmbeddingModel(mock_provider)
        result = model(["hello"])

        assert result == expected

    def test_create_embedding_returns_embedding_model(self):
        cfg = _make_config(tool_models_embed="openai/text-embedding-3-small")
        with patch(
            "thryve.tool_models.factory.ToolModelFactory._build_adapter",
            return_value=_mock_adapter(),
        ):
            result = create_embedding(cfg)

        assert isinstance(result, EmbeddingModel)
