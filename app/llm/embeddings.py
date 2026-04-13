"""Embedding client with retry, circuit breaker, and Redis cache."""

import hashlib
import struct

from app.config import settings
from app.db.redis import get_redis
from app.llm.client import get_openai_client
from app.llm.resilience import CircuitBreaker, with_retry
from app.llm.resilience.circuit_breaker import CircuitOpenError
from app.observability.logging import get_logger

logger = get_logger(__name__)

_embed_circuit = CircuitBreaker(failure_threshold=5, recovery_timeout_sec=60.0)

CACHE_PREFIX = "emb:"
CACHE_TTL_SEC = 7 * 24 * 3600  # 7 days


def _cache_key(text: str) -> str:
    h = hashlib.sha256(f"{settings.embedding_model}:{text}".encode()).hexdigest()
    return f"{CACHE_PREFIX}{h}"


def _pack_embedding(vec: list[float]) -> bytes:
    return struct.pack(f"{len(vec)}f", *vec)


def _unpack_embedding(data: bytes) -> list[float]:
    count = len(data) // 4
    return list(struct.unpack(f"{count}f", data))


async def _get_cached(keys: list[str]) -> list[list[float] | None]:
    try:
        r = await get_redis()
        values = await r.mget(keys)
        return [_unpack_embedding(v) if v else None for v in values]
    except Exception:
        return [None] * len(keys)


async def _set_cached(pairs: list[tuple[str, list[float]]]) -> None:
    if not pairs:
        return
    try:
        r = await get_redis()
        pipe = r.pipeline(transaction=False)
        for key, vec in pairs:
            pipe.setex(key, CACHE_TTL_SEC, _pack_embedding(vec))
        await pipe.execute()
    except Exception:
        pass


async def embed_texts(texts: list[str]) -> tuple[list[list[float]], int]:
    """Return (embeddings, total_tokens_used). Tokens are 0 on full cache hit."""
    if not texts:
        return [], 0

    keys = [_cache_key(t) for t in texts]
    cached = await _get_cached(keys)

    miss_indices = [i for i, c in enumerate(cached) if c is None]
    if not miss_indices:
        logger.debug("embedding_cache_hit", count=len(texts))
        return [c for c in cached if c is not None], 0

    miss_texts = [texts[i] for i in miss_indices]
    client = get_openai_client()

    async def _call() -> tuple[list[list[float]], int]:
        return await _embed_circuit.call(
            lambda: with_retry(
                lambda: _embed_create(client, miss_texts),
                max_retries=3,
                timeout_sec=30.0,
            )
        )

    try:
        fresh, tokens_used = await _call()
    except CircuitOpenError:
        raise
    except Exception:
        raise

    await _set_cached([(keys[miss_indices[j]], fresh[j]) for j in range(len(fresh))])

    results: list[list[float]] = []
    miss_iter = iter(fresh)
    for c in cached:
        results.append(c if c is not None else next(miss_iter))

    logger.debug("embedding_cache_result", total=len(texts), hits=len(texts) - len(miss_indices), misses=len(miss_indices))
    return results, tokens_used


async def _embed_create(client, texts: list[str]) -> tuple[list[list[float]], int]:
    resp = await client.embeddings.create(model=settings.embedding_model, input=texts)
    tokens_used = getattr(resp.usage, "total_tokens", 0) if resp.usage else 0
    embeddings = [d.embedding for d in sorted(resp.data, key=lambda x: x.index)]
    return embeddings, tokens_used


async def embed_single(text: str) -> tuple[list[float], int]:
    """Return (embedding_vector, tokens_used)."""
    results, tokens = await embed_texts([text])
    return (results[0] if results else []), tokens
