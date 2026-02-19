"""Thryve – main entry class that wires all subsystems together."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any, Callable

from thryve.config.schema import Config
from thryve.agent.agent import Agent
from thryve.agent.models import LoopConfig, TurnResult
from thryve.agent.multi_agent import MultiAgentOrchestrator
from thryve.providers.adapter import ProviderAdapter
from thryve.context.manager import ContextManager
from thryve.context.models import Message, ProviderInfo
from thryve.graph.executor import GraphExecutor
from thryve.graph.graph import Graph
from thryve.memory.manager import MemoryManager
from thryve.memory.types import MemoryChunk
from thryve.tools.models import Tool
from thryve.tools.registry import ToolRegistry
from thryve.embedding import EmbeddingModel, create_embedding
from thryve.llm import create_llm
from thryve.tool_models.base import OCRProvider
from thryve.utils import get_logger

logger = get_logger("thryve")


def _create_memory(
    config: Config,
    embedding_fn: Callable[[list[str]], list[list[float]]] | None = None,
) -> MemoryManager:
    """Create a :class:`MemoryManager` from config."""
    return MemoryManager(
        storage_path=config.memory.storage_path,
        embedding_fn=embedding_fn,
        short_term_retention_days=config.memory.short_term_retention_days,
        vector_weight=config.memory.vector_weight,
        bm25_weight=config.memory.bm25_weight,
    )


class Thryve:
    """Top-level facade for the Thryve framework.

    Initializes LLM, embedding, memory, context, agent, and graph subsystems
    in the correct dependency order and exposes a unified public API.

    Usage::

        from thryve import Thryve
        from thryve.config import load_config

        app = Thryve()
        reply = app.chat("Hello!")
    """

    def __init__(self, config: Config | None = None) -> None:
        self.config = config or Config()

        # 1. LLM (no deps)
        self.llm: ProviderAdapter = self._init_llm()
        # 2. Tool models (embed, OCR, …)
        self.embedding: EmbeddingModel | None = self._init_embedding()
        self.ocr: OCRProvider | None = self._init_tool_models()
        # 3. Memory (depends on embedding)
        self.memory: MemoryManager = self._init_memory()
        # 4. Context
        self.context: ContextManager = self._init_context()
        # 5. Tools
        self._tool_registry = ToolRegistry()
        # 6. Agent orchestrator
        self.agent_orchestrator = MultiAgentOrchestrator()
        # 7. Graph executor
        self.graph_executor = GraphExecutor()

        logger.info(
            "Thryve initialised (provider=%s, embed=%s)",
            self.llm.get_info().provider,
            self.embedding.info.model if self.embedding else "none",
        )

    # ------------------------------------------------------------------
    # Subsystem initialisation
    # ------------------------------------------------------------------

    def _init_llm(self) -> ProviderAdapter:
        return create_llm(self.config)

    def _init_embedding(self) -> EmbeddingModel | None:
        try:
            model = create_embedding(self.config)
            if model is None:
                logger.info(
                    "No embed model configured (tool_models.embed or role=embed); "
                    "memory will use keyword-only search"
                )
            return model
        except Exception as exc:
            logger.warning("Embedding model init failed (%s); falling back to keyword-only search", exc)
            return None

    def _init_tool_models(self) -> OCRProvider | None:
        """Initialise optional tool models beyond embedding.

        Currently a hook for Phase 1.4 (OCR).  Additional tool models
        (reranker, STT, …) should be resolved here and stored as attributes.
        """
        return None  # Phase 1.4 will populate OCR here

    def _init_memory(self) -> MemoryManager:
        emb_fn = self.embedding.embed if self.embedding else None
        return _create_memory(self.config, embedding_fn=emb_fn)

    def _init_context(self) -> ContextManager:
        from thryve.context.compression import get_strategy

        compression = self.config.context.compression
        strategy = get_strategy(
            compression,
            llm=self.llm,
        ) if compression == "summarize" else get_strategy("truncate")

        return ContextManager(
            max_tokens=self.config.context.max_tokens,
            strategy=strategy,
        )

    # ==================================================================
    # Chat interface
    # ==================================================================

    async def chat_async(self, message: str, session_id: str | None = None) -> str:
        """Async LLM chat with optional memory retrieval."""
        memories: list[MemoryChunk] = []
        try:
            memories = self.memory.search(message, top_k=5)
        except Exception:
            pass

        messages = self._build_messages(message, memories)
        response = await self.llm.chat(messages)

        try:
            self.memory.append_to_short_term(f"User: {message}")
            self.memory.append_to_short_term(f"Assistant: {response.content}")
        except Exception:
            pass

        return response.content

    async def chat_stream_async(
        self, message: str, session_id: str | None = None,
    ) -> AsyncIterator[str]:
        """Async streaming chat – yields text chunks as they arrive."""
        memories: list[MemoryChunk] = []
        try:
            memories = self.memory.search(message, top_k=5)
        except Exception:
            pass
        messages = self._build_messages(message, memories)
        full_content: list[str] = []
        async for chunk in self.llm.chat_stream(messages):
            full_content.append(chunk)
            yield chunk
        full_text = "".join(full_content)
        try:
            self.memory.append_to_short_term(f"User: {message}")
            self.memory.append_to_short_term(f"Assistant: {full_text}")
        except Exception:
            pass

    async def chat_with_agent_async(
        self,
        message: str,
        agent_name: str = "default",
        **kwargs: Any,
    ) -> TurnResult:
        """Async agent chat – the agent can call registered tools."""
        agent = self._get_or_create_agent(agent_name)
        return await agent.run(message, context=self.context, **kwargs)

    async def execute_graph_async(
        self,
        graph: Graph,
        inputs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Async DAG workflow execution."""
        return await self.graph_executor.execute(graph, inputs)

    # ---- sync wrappers ------------------------------------------------

    def chat(self, message: str, session_id: str | None = None) -> str:
        return asyncio.run(self.chat_async(message, session_id=session_id))

    def chat_stream(
        self,
        message: str,
        session_id: str | None = None,
        callback: Callable[[str], None] | None = None,
    ) -> str:
        full: list[str] = []

        async def _consume() -> str:
            async for chunk in self.chat_stream_async(message, session_id=session_id):
                full.append(chunk)
                if callback:
                    callback(chunk)
            return "".join(full)

        return asyncio.run(_consume())

    def chat_with_agent(
        self,
        message: str,
        agent_name: str = "default",
        **kwargs: Any,
    ) -> TurnResult:
        return asyncio.run(self.chat_with_agent_async(message, agent_name=agent_name, **kwargs))

    def execute_graph(
        self,
        graph: Graph,
        inputs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return asyncio.run(self.execute_graph_async(graph, inputs))

    # ==================================================================
    # Memory interface
    # ==================================================================

    def add_to_memory(self, content: str, permanent: bool = False) -> None:
        if permanent:
            self.memory.promote_to_long_term(content)
        else:
            self.memory.append_to_short_term(content)

    def search_memory(self, query: str, top_k: int = 5) -> list[MemoryChunk]:
        return self.memory.search(query, top_k=top_k)

    # ==================================================================
    # Tool interface
    # ==================================================================

    def register_tool(self, tool: Tool) -> None:
        self._tool_registry.register(tool)

    def list_tools(self) -> list[Tool]:
        return self._tool_registry.list_tools()

    # ==================================================================
    # Agent interface
    # ==================================================================

    def register_agent(self, agent: Agent) -> None:
        self.agent_orchestrator.register_agent(agent)

    # ==================================================================
    # Introspection
    # ==================================================================

    def get_llm_info(self) -> ProviderInfo:
        return self.llm.get_info()

    # ==================================================================
    # Internals
    # ==================================================================

    def _build_messages(
        self, user_message: str, memories: list[MemoryChunk],
    ) -> list[Message]:
        messages: list[Message] = []

        if memories:
            ctx_text = "\n".join(f"- {m.text}" for m in memories)
            messages.append(
                Message(
                    role="system",
                    content=f"Relevant context from memory:\n{ctx_text}",
                )
            )

        messages.append(Message(role="user", content=user_message))
        return messages

    def _get_or_create_agent(self, name: str) -> Agent:
        agent = self.agent_orchestrator.labor_market.get(name)
        if agent is not None:
            return agent

        agent = Agent(
            name=name,
            llm=self.llm,
            tools=self._tool_registry.list_tools(),
            config=LoopConfig(
                max_turns=self.config.agent.max_tool_iterations,
                max_steps_per_turn=5,
                loop_detection_window=3,
                enable_auto_continue=True,
            ),
        )
        self.agent_orchestrator.register_agent(agent)
        return agent
