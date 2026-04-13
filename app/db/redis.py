"""Async Redis client (singleton). Used for embedding cache and rate limiting."""

import redis.asyncio as aioredis

from app.config import settings
from app.observability.logging import get_logger

logger = get_logger(__name__)

_pool: aioredis.Redis | None = None


async def get_redis() -> aioredis.Redis:
    global _pool
    if _pool is None:
        _pool = aioredis.from_url(
            settings.redis_url,
            decode_responses=False,
            max_connections=settings.redis_max_connections,
            socket_timeout=settings.redis_socket_timeout_sec,
            socket_connect_timeout=settings.redis_socket_connect_timeout_sec,
        )
    return _pool


async def close_redis() -> None:
    global _pool
    if _pool is not None:
        await _pool.aclose()
        _pool = None
        logger.info("redis_closed")
