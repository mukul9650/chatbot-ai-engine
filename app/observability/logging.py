"""Structured logging (tenant_id, request_id)."""

import logging
import sys
from typing import Any

import structlog

from app.config import settings

# Third-party loggers that produce excessive noise in normal operation.
# OTEL SDK retries spam WARNING when the collector (Jaeger) is unreachable.
# urllib3 repeats connection-refused errors on every retry attempt.
_QUIET_LOGGERS: list[tuple[str, int]] = [
    ("opentelemetry.exporter.otlp.proto.http", logging.ERROR),
    ("opentelemetry.sdk.trace.export", logging.ERROR),
    ("urllib3.connectionpool", logging.ERROR),
    # Uvicorn access logs already handled by middleware; silence the duplicate
    ("uvicorn.access", logging.WARNING),
]


def configure_logging() -> None:
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, settings.log_level.upper(), logging.INFO)
        ),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(file=sys.stdout),
        cache_logger_on_first_use=True,
    )

    for logger_name, level in _QUIET_LOGGERS:
        logging.getLogger(logger_name).setLevel(level)


def get_logger(*args: Any, **kwargs: Any) -> structlog.BoundLogger:
    return structlog.get_logger(*args, **kwargs)
