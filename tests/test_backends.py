"""Tests for the provider factory and adapter (no real API calls)."""

from thryve.providers.factory import ProviderFactory
from thryve.providers.param import BaseProviderParam


class TestProviderFactory:
    def test_list_providers(self):
        import thryve.providers  # noqa: F401 – trigger registration

        names = ProviderFactory.list_providers()
        assert "openai" in names
        assert "ollama" in names
        assert "llama_capp" in names
        assert "transformers" in names

    def test_unknown_provider_raises(self):
        import pytest

        with pytest.raises(ValueError, match="Unknown provider"):
            ProviderFactory.create("nonexistent", {})
