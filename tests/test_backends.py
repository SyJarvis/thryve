"""Tests for the backend factory and adapter (no real API calls)."""

from thryve.core.backends.factory import BackendFactory
from thryve.core.backends.param import BaseBackendParam


class TestBackendFactory:
    def test_list_backends(self):
        # Trigger registration.
        import thryve.core.backends  # noqa: F401

        names = BackendFactory.list_backends()
        assert "openai" in names
        assert "ollama" in names
        assert "llama_capp" in names
        assert "transformers" in names

    def test_unknown_backend_raises(self):
        import pytest

        with pytest.raises(ValueError, match="Unknown backend"):
            BackendFactory.create("nonexistent", {})
