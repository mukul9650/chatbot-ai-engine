"""Prometheus metrics for production observability.

Exposed at GET /metrics when metrics_enabled=True.
"""

from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST

from app.config import settings
from app.observability.logging import get_logger

logger = get_logger(__name__)

# HTTP
http_requests_total = Counter(
    "http_requests_total",
    "Total HTTP requests",
    ["method", "path", "status"],
)
http_request_duration_seconds = Histogram(
    "http_request_duration_seconds",
    "HTTP request latency in seconds",
    ["path"],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)

# Chat
chat_request_duration_seconds = Histogram(
    "chat_request_duration_seconds",
    "End-to-end chat request latency",
    ["stream"],
    buckets=(0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 60.0),
)
chat_tokens_total = Counter(
    "chat_tokens_total",
    "Tokens used by chat",
    ["type"],  # input | output
)

# RAG pipeline
retrieval_duration_seconds = Histogram(
    "retrieval_duration_seconds",
    "Retrieval (hybrid search + optional rerank) latency",
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0),
)
rerank_duration_seconds = Histogram(
    "rerank_duration_seconds",
    "Rerank step latency",
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0),
)

# Response cache
response_cache_hits_total = Counter("response_cache_hits_total", "Chat response cache hits")
response_cache_misses_total = Counter("response_cache_misses_total", "Chat response cache misses")


def record_request(method: str, path: str, status: int, duration_sec: float) -> None:
    if not getattr(settings, "metrics_enabled", True):
        return
    try:
        status_str = str(status)
        http_requests_total.labels(method=method, path=path, status=status_str).inc()
        http_request_duration_seconds.labels(path=path).observe(duration_sec)
    except Exception as e:
        logger.debug("metrics_record_request_error", error=str(e))


def record_usage(tenant_id: str, bot_id: str, input_tokens: int, output_tokens: int) -> None:
    if not getattr(settings, "metrics_enabled", True):
        return
    try:
        chat_tokens_total.labels(type="input").inc(input_tokens)
        chat_tokens_total.labels(type="output").inc(output_tokens)
    except Exception as e:
        logger.debug("metrics_record_usage_error", error=str(e))


def record_chat_latency(stream: bool, duration_sec: float) -> None:
    if not getattr(settings, "metrics_enabled", True):
        return
    try:
        chat_request_duration_seconds.labels(stream=str(stream).lower()).observe(duration_sec)
    except Exception as e:
        logger.debug("metrics_record_chat_latency_error", error=str(e))


def record_retrieval_latency(duration_sec: float) -> None:
    if not getattr(settings, "metrics_enabled", True):
        return
    try:
        retrieval_duration_seconds.observe(duration_sec)
    except Exception as e:
        logger.debug("metrics_record_retrieval_latency_error", error=str(e))


def record_rerank_latency(duration_sec: float) -> None:
    if not getattr(settings, "metrics_enabled", True):
        return
    try:
        rerank_duration_seconds.observe(duration_sec)
    except Exception as e:
        logger.debug("metrics_record_rerank_latency_error", error=str(e))


def record_response_cache_hit() -> None:
    if not getattr(settings, "metrics_enabled", True):
        return
    try:
        response_cache_hits_total.inc()
    except Exception:
        pass


def record_response_cache_miss() -> None:
    if not getattr(settings, "metrics_enabled", True):
        return
    try:
        response_cache_misses_total.inc()
    except Exception:
        pass


def get_metrics_output() -> tuple[bytes, str]:
    """Return (body, content_type) for GET /metrics."""
    return generate_latest(), CONTENT_TYPE_LATEST
