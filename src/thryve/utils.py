"""Shared utility functions for the Thryve framework."""

from __future__ import annotations

import asyncio
import logging
import re
from functools import wraps
from typing import Any, Callable, TypeVar

T = TypeVar("T")

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def get_logger(name: str) -> logging.Logger:
    """Return a consistently-configured logger."""
    logger = logging.getLogger(f"thryve.{name}")
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("[%(asctime)s] %(name)s %(levelname)s: %(message)s", datefmt="%H:%M:%S")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


# ---------------------------------------------------------------------------
# Token counting (simple estimation – swap in tiktoken later)
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"\S+")


def estimate_tokens(text: str) -> int:
    """Rough token estimate: ~1 token per 0.75 words (English heuristic).

    For CJK text each character is ~1 token; for English ~4 chars per token.
    This is intentionally cheap – callers needing accuracy should use tiktoken.
    """
    # Heuristic: count words, multiply by 1.3 for sub-word pieces.
    words = _WORD_RE.findall(text)
    return max(1, int(len(words) * 1.3))


# ---------------------------------------------------------------------------
# Retry decorator
# ---------------------------------------------------------------------------

class RetryableError(Exception):
    """Raise this (or a subclass) to indicate the operation may be retried."""


def with_retry(
    max_retries: int = 3,
    backoff: float = 1.0,
    retryable: tuple[type[BaseException], ...] = (RetryableError,),
) -> Callable:
    """Async retry decorator with exponential back-off.

    Usage::

        @with_retry(max_retries=3)
        async def call_api(...):
            ...
    """

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            last_exc: BaseException | None = None
            for attempt in range(max_retries):
                try:
                    return await func(*args, **kwargs)
                except retryable as exc:
                    last_exc = exc
                    if attempt < max_retries - 1:
                        wait = backoff * (2 ** attempt)
                        await asyncio.sleep(wait)
            raise last_exc  # type: ignore[misc]

        return wrapper

    return decorator


# ---------------------------------------------------------------------------
# Misc helpers
# ---------------------------------------------------------------------------

def truncate(text: str, max_length: int = 2000, suffix: str = "...") -> str:
    """Truncate *text* to *max_length* characters, appending *suffix* if cut."""
    if len(text) <= max_length:
        return text
    return text[: max_length - len(suffix)] + suffix
