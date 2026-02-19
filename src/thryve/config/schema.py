"""Thryve configuration schema — single source of truth."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class ModelConfig(BaseModel):
    """Capability declaration for a specific model.

    ``role`` distinguishes how the model is used in the pipeline:

    - ``"chat"``  — conversational / instruction-following (default)
    - ``"embed"`` — embedding / vector representation only

    OCR and rerank roles are reserved for future use.
    """

    id: str
    role: Literal["chat", "embed"] = "chat"
    vision: bool = False
    tool: bool = True
    level: str = "medium"


class ProviderConfig(BaseModel):
    """Any OpenAI-compatible LLM provider."""

    base_url: str
    api_key: str = ""
    models: list[str | ModelConfig] = Field(default_factory=list)


class RoutingRule(BaseModel):
    """Single routing rule matching user input to a model level."""

    keywords: list[str] = Field(default_factory=list)
    min_length: int | None = None
    max_length: int | None = None
    level: str = "medium"
    priority: int = 0


class RoutingConfig(BaseModel):
    """Model routing configuration."""

    auto: bool = False
    rules: list[RoutingRule] = Field(default_factory=list)


class ToolModelsConfig(BaseModel):
    """Explicit assignments for non-chat tool models.

    Each field accepts a ``"provider/model"`` reference string, identical in
    format to ``agent.model``.  When set, this takes precedence over
    auto-discovery via ``ModelConfig.role``.

    Example::

        tool_models:
          embed: "openai/text-embedding-3-small"
          ocr: "easyocr/default"    # Phase 1.4
    """

    embed: str | None = None
    ocr: str | None = None    # reserved for Phase 1.4
    rerank: str | None = None  # reserved for future use


class AgentConfig(BaseModel):
    """Agent behaviour settings."""

    model: str = "ollama/qwen3"
    max_tokens: int = 8192
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tool_iterations: int = 20


class MemoryConfig(BaseModel):
    """Memory subsystem settings."""

    storage_path: str = "~/.thryve/data/memory.db"
    short_term_retention_days: int = Field(default=7, ge=1)
    vector_weight: float = Field(default=0.7, ge=0.0, le=1.0)
    bm25_weight: float = Field(default=0.3, ge=0.0, le=1.0)


class ContextConfig(BaseModel):
    """Context window management."""

    max_tokens: int = Field(default=8000, ge=1)
    compression: str = "truncate"


class Config(BaseSettings):
    """Root configuration for the Thryve framework.

    Supports environment variables prefixed with ``THRYVE_`` and nested
    delimiter ``__``.  Example: ``THRYVE_AGENT__TEMPERATURE=0.5``.
    """

    model_config = SettingsConfigDict(
        env_prefix="THRYVE_",
        env_nested_delimiter="__",
        extra="ignore",
    )

    agent: AgentConfig = Field(default_factory=AgentConfig)
    providers: dict[str, ProviderConfig] = Field(default_factory=dict)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    context: ContextConfig = Field(default_factory=ContextConfig)
    routing: RoutingConfig = Field(default_factory=RoutingConfig)
    tool_models: ToolModelsConfig = Field(default_factory=ToolModelsConfig)
