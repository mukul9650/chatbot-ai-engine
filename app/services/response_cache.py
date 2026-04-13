"""Redis-backed response cache for chat (non-streaming).

Cache key: hash(tenant_id + bot_id + normalized_message).
Only used when chat_history is empty so repeated identical first queries hit cache.
"""

import hashlib
import json

from app.config import settings
from app.db.redis import get_redis
from app.observability.logging import get_logger
from app.observability.metrics import record_response_cache_hit, record_response_cache_miss

logger = get_logger(__name__)

_CACHE_PREFIX = "chat_res:"


def _cache_key(tenant_id: str, bot_id: str, message: str) -> str:
    normalized = message.strip().lower()
    h = hashlib.sha256(f"{tenant_id}:{bot_id}:{normalized}".encode()).hexdigest()
    return f"{_CACHE_PREFIX}{h}"


def _serialize(reply: str, session_id: str | None, sources: list | None, model: str | None, input_tokens: int | None, output_tokens: int | None, latency_ms: float | None) -> str:
    return json.dumps({
        "reply": reply,
        "session_id": session_id,
        "sources": sources,
        "model": model,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "latency_ms": latency_ms,
    })


def _deserialize(payload: str) -> dict:
    return json.loads(payload)


async def get_cached(tenant_id: str, bot_id: str, message: str):
    """Return cached ChatResult-like dict or None if miss/disabled/error."""
    if not settings.response_cache_enabled:
        return None
    try:
        redis = await get_redis()
        key = _cache_key(tenant_id, bot_id, message)
        raw = await redis.get(key)
        if raw is None:
            record_response_cache_miss()
            return None
        record_response_cache_hit()
        data = _deserialize(raw.decode() if isinstance(raw, bytes) else raw)
        logger.debug("response_cache_hit", tenant_id=tenant_id, bot_id=bot_id, key=key[:32])
        return data
    except Exception as e:
        logger.debug("response_cache_get_error", error=str(e))
        return None


async def set_cached(
    tenant_id: str,
    bot_id: str,
    message: str,
    reply: str,
    session_id: str | None = None,
    sources: list | None = None,
    model: str | None = None,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    latency_ms: float | None = None,
) -> None:
    """Store response in cache. Fire-and-forget."""
    if not settings.response_cache_enabled:
        return
    try:
        redis = await get_redis()
        key = _cache_key(tenant_id, bot_id, message)
        payload = _serialize(reply, session_id, sources, model, input_tokens, output_tokens, latency_ms)
        await redis.setex(key, settings.response_cache_ttl_sec, payload)
    except Exception as e:
        logger.debug("response_cache_set_error", error=str(e))
