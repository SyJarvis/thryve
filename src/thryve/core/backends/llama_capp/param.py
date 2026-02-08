"""llama_capp backend parameters (stub)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from thryve.core.backends.param import BaseBackendParam


@dataclass
class LlamaCappBackendParam(BaseBackendParam):
    """Parameters for the llama.cpp backend (stub)."""

    model: str = ""
    model_path: str = ""
    n_ctx: int = 4096
    n_gpu_layers: int = -1
    extra: dict[str, Any] = field(default_factory=dict)
