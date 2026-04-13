"""Application lifespan: startup and shutdown. DB, Redis, metrics, warmup."""

from contextlib import asynccontextmanager
from fastapi import FastAPI

from app.config import settings
from app.db.session import init_db, close_db
from app.db.redis import get_redis, close_redis
from app.observability.logging import get_logger

logger = get_logger(__name__)


async def _setup_prometheus() -> None:
    """Initialize Prometheus/metrics. Placeholder for prometheus_client or statsd."""
    pass


async def _warmup() -> None:
    """Optional warmup: DB ping, Redis ping, LLM client init, etc."""
    try:
        await init_db()
        logger.info("lifespan_warmup", message="DB init ok")
    except Exception as e:
        logger.warning("lifespan_warmup_failed", error=str(e))
    try:
        r = await get_redis()
        await r.ping()
        logger.info("lifespan_warmup", message="Redis ping ok")
    except Exception as e:
        logger.warning("lifespan_redis_warmup_failed", error=str(e))


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: init DB pool, Redis, Prometheus, warmup. Shutdown: close DB/Redis, cleanup."""
    await _setup_prometheus()
    await _warmup()
    logger.info("lifespan_started", log_level=settings.log_level)

    yield

    await close_redis()
    await close_db()
    logger.info("lifespan_stopped")
