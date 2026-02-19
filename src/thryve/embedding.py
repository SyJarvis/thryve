"""Top-level embedding facade."""

from __future__ import annotations

from typing import Any

from thryve.config.schema import Config, ProviderConfig
from thryve.providers.adapter import ProviderAdapter
from thryve.utils import run_sync


class EmbeddingModel:
    """Thin wrapper that provides a synchronous ``embed()`` callable for the memory system.

    Internally delegates to the async ``ProviderAdapter.embed()`` via
    :func:`run_sync` so that callers do not need to manage event loops.
    """

    def __init__(self, adapter: ProviderAdapter, model: str | None = None) -> None:
        self._adapter = adapter
        self._model = model

    def embed(self, texts: list[str]) -> list[list[float]]:
        kwargs: dict[str, Any] = {}
        if self._model:
            kwargs["model"] = self._model
        return run_sync(self._adapter.embed(texts, **kwargs))

    def __call__(self, texts: list[str]) -> list[list[float]]:
        return self.embed(texts)


def create_embedding(config: Config) -> EmbeddingModel:
    """Create an :class:`EmbeddingModel` from *config*.

    Uses the same provider/model as the agent config.  In the future this
    may be split into its own config section.
    """
    import thryve.providers  # noqa: F401 — ensure providers are registered

    from thryve.llm import _parse_model_ref

    provider_name, model_name = _parse_model_ref(config.agent.model)
    provider_cfg = config.providers.get(provider_name)
    if provider_cfg is None:
        provider_cfg = ProviderConfig(base_url="")

    params: dict[str, Any] = {"model": model_name}
    if provider_cfg.api_key:
        params["api_key"] = provider_cfg.api_key
    if provider_cfg.base_url:
        params["base_url"] = provider_cfg.base_url

    adapter = ProviderAdapter(provider_name, params)
    return EmbeddingModel(adapter, model=model_name)
