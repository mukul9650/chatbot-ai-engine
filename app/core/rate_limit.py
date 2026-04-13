"""Redis-backed sliding-window rate limiter with FastAPI dependency.

Uses Redis sorted sets for an atomic sliding window that survives restarts
and is shared across all Gunicorn/Uvicorn workers.
"""

from time import time
from uuid import uuid4

from fastapi import Depends, Request

from app.config import settings
from app.core.exceptions import rate_limited
from app.core.security import require_internal_or_embed
from app.core.tenant import TenantContext
from app.db.redis import get_redis
from app.observability.logging import get_logger

logger = get_logger(__name__)


async def check_rate_limit(
    request: Request,
    key: str,
    max_per_window: int = settings.rate_limit_default_max,
) -> None:
    """Raise 429 if the key exceeds max_per_window requests within the window.

    Implementation: Redis sorted set where each member is a unique request ID
    scored by its timestamp. On every call we prune expired entries, check the
    count, and add the current request — all inside a single pipeline for
    atomicity.
    """
    redis = await get_redis()
    rk = f"rl:{key}"
    now = time()
    window_start = now - settings.rate_limit_window_sec
    member = f"{now}:{uuid4().hex[:8]}"

    pipe = redis.pipeline(transaction=True)
    pipe.zremrangebyscore(rk, "-inf", window_start)
    pipe.zcard(rk)
    pipe.zadd(rk, {member: now})
    pipe.expire(rk, settings.rate_limit_window_sec)
    results = await pipe.execute()

    current_count = results[1]
    if current_count >= max_per_window:
        await redis.zrem(rk, member)
        raise rate_limited(settings.rate_limit_window_sec)


async def require_chat_rate_limit(
    request: Request,
    ctx: TenantContext = Depends(require_internal_or_embed),
) -> TenantContext:
    """FastAPI dependency: enforce per-tenant rate limit on chat endpoints."""
    await check_rate_limit(
        request,
        key=f"chat:{ctx.tenant_id}",
        max_per_window=settings.rate_limit_chat_max,
    )
    return ctx
