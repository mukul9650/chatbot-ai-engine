"""Retry with exponential backoff and optional timeout for LLM calls."""

import asyncio
import random
from collections.abc import Awaitable, Callable
from typing import TypeVar

T = TypeVar("T")

# Defaults: 3 retries, 30s timeout per attempt, exponential backoff 1s/2s/4s
DEFAULT_MAX_RETRIES = 3
DEFAULT_TIMEOUT_SEC = 30.0
DEFAULT_BACKOFF_BASE_SEC = 1.0
DEFAULT_JITTER_SEC = 0.5


async def with_retry(
    coro_fn: Callable[[], Awaitable[T]],
    *,
    max_retries: int = DEFAULT_MAX_RETRIES,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    backoff_base_sec: float = DEFAULT_BACKOFF_BASE_SEC,
    jitter_sec: float = DEFAULT_JITTER_SEC,
    retry_on: tuple[type[Exception], ...] = (Exception,),
) -> T:
    """
    Run coro_fn() with timeout and exponential backoff retries.
    coro_fn is a no-arg callable that returns an awaitable (e.g. lambda: client.chat.completions.create(...)).
    """
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return await asyncio.wait_for(coro_fn(), timeout=timeout_sec)
        except asyncio.TimeoutError as e:
            last_exc = e
            if attempt == max_retries:
                raise
        except retry_on as e:
            last_exc = e
            if attempt == max_retries:
                raise
        if attempt < max_retries:
            delay = backoff_base_sec * (2**attempt) + random.uniform(0, jitter_sec)
            await asyncio.sleep(delay)
    raise last_exc  # type: ignore[misc]
