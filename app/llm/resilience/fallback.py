"""Fallback when LLM call fails or circuit is open."""

from collections.abc import Awaitable, Callable
from typing import TypeVar

from app.llm.resilience.circuit_breaker import CircuitOpenError

T = TypeVar("T")


async def with_fallback(
    coro_fn: Callable[[], Awaitable[T]],
    fallback: T,
    catch: tuple[type[Exception], ...] = (CircuitOpenError, Exception),
) -> T:
    """
    Run coro_fn(); on exception (or circuit open), return fallback instead of raising.
    Use for non-critical LLM calls where a default response is acceptable.
    """
    try:
        return await coro_fn()
    except catch:
        return fallback
