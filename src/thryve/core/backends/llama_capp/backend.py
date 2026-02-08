"""llama_capp backend (stub – not yet implemented)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any, Self

from thryve.core.backends.base import BaseBackend
from thryve.core.backends.llama_capp.param import LlamaCappBackendParam
from thryve.core.context.models import BackendInfo, ChatResponse, Message


class LlamaCappBackend(BaseBackend):
    """Placeholder for the llama.cpp Python bindings backend."""

    def __init__(self, param: LlamaCappBackendParam) -> None:
        self._param = param

    def generate(self, messages: list[Message], **kwargs: Any) -> ChatResponse:
        raise NotImplementedError("llama_capp backend is not yet implemented")

    async def generate_async(self, messages: list[Message], **kwargs: Any) -> ChatResponse:
        raise NotImplementedError("llama_capp backend is not yet implemented")

    async def generate_stream(self, messages: list[Message], **kwargs: Any) -> AsyncIterator[str]:
        raise NotImplementedError("llama_capp backend is not yet implemented")
        yield ""  # make this a generator  # pragma: no cover

    def embeddings(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        raise NotImplementedError("llama_capp backend is not yet implemented")

    def bind_tools(self, tools: list[Any]) -> Self:
        raise NotImplementedError("llama_capp backend is not yet implemented")

    def get_info(self) -> BackendInfo:
        return BackendInfo(
            provider="llama_capp",
            model=self._param.model or self._param.model_path,
            supports_vision=False,
            supports_tools=False,
        )
