"""Circuit breaker to avoid cascading when LLM provider is unstable."""

import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import TypeVar

T = TypeVar("T")


class CircuitBreaker:
    """
    In-memory circuit breaker. After failure_threshold failures, the circuit opens
    and calls fail fast until recovery_timeout_sec has passed (then half-open).
    """

    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout_sec: float = 60.0,
    ):
        self.failure_threshold = failure_threshold
        self.recovery_timeout_sec = recovery_timeout_sec
        self._failures = 0
        self._last_failure_time: float | None = None
        self._state: str = "closed"  # closed | open | half_open
        self._lock = asyncio.Lock()

    @property
    def is_open(self) -> bool:
        if self._state == "closed":
            return False
        if self._state == "open":
            if self._last_failure_time is None:
                return True
            if time.monotonic() - self._last_failure_time >= self.recovery_timeout_sec:
                self._state = "half_open"
                return False
            return True
        # half_open: allow one call through
        return False

    async def record_success(self) -> None:
        async with self._lock:
            self._failures = 0
            self._state = "closed"

    async def record_failure(self) -> None:
        async with self._lock:
            self._last_failure_time = time.monotonic()
            self._failures += 1
            if self._failures >= self.failure_threshold:
                self._state = "open"

    async def call(self, coro_fn: Callable[[], Awaitable[T]]) -> T:
        """Execute coro_fn through the circuit. Raises CircuitOpenError if circuit is open."""
        if self.is_open:
            raise CircuitOpenError("Circuit breaker is open")
        try:
            result = await coro_fn()
            await self.record_success()
            return result
        except Exception:
            await self.record_failure()
            raise


class CircuitOpenError(Exception):
    """Raised when the circuit breaker is open and the call is rejected."""

    pass
