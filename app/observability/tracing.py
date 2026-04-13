"""OpenTelemetry tracing. Enable with tracing_enabled=True and OTEL_EXPORTER_OTLP_ENDPOINT set.

Includes a pre-flight connectivity check: if the OTLP collector (Jaeger, etc.) is not
reachable at startup, tracing is disabled gracefully instead of spamming retry errors.
"""

import logging
import os
import socket
from contextlib import contextmanager
from urllib.parse import urlparse
from typing import Generator

from app.config import settings
from app.observability.logging import get_logger

logger = get_logger(__name__)

_tracer = None

# Suppress the urllib3 / requests retry noise from inside the OTEL SDK exporters.
# These produce WARNING-level spam every few seconds when the collector is unreachable.
_NOISY_OTEL_LOGGERS = [
    "opentelemetry.exporter.otlp.proto.http",
    "opentelemetry.sdk.trace.export",
    "urllib3.connectionpool",
]


def _silence_otel_export_noise() -> None:
    """Raise the log level on OTEL SDK internals to ERROR so retry spam is hidden."""
    for name in _NOISY_OTEL_LOGGERS:
        logging.getLogger(name).setLevel(logging.ERROR)


def _collector_reachable(endpoint: str, timeout_sec: float = 2.0) -> bool:
    """TCP-probe the OTLP collector before setting up the exporter.

    Returns True only if the host:port accepts a connection within timeout_sec.
    Prevents the BatchSpanProcessor from queuing spans that will never export,
    and stops the retry-error log flood when Jaeger isn't running.
    """
    try:
        parsed = urlparse(endpoint)
        host = parsed.hostname or "localhost"
        port = parsed.port or (443 if parsed.scheme == "https" else 4318)
        with socket.create_connection((host, port), timeout=timeout_sec):
            return True
    except OSError:
        return False


def setup_tracing(app=None):
    """Initialize OpenTelemetry and optionally instrument FastAPI.

    Requires: tracing_enabled=True and OTEL_EXPORTER_OTLP_ENDPOINT set.
    Silently disables tracing if the collector is unreachable at startup.
    """
    _silence_otel_export_noise()

    if not getattr(settings, "tracing_enabled", False):
        return

    endpoint = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT") or os.environ.get("OTEL_EXPORTER_OTLP_HTTP_ENDPOINT")
    if not endpoint:
        logger.info("tracing_skipped", reason="OTEL_EXPORTER_OTLP_ENDPOINT not set")
        return

    # Pre-flight: skip tracing if the collector can't be reached right now.
    if not _collector_reachable(endpoint):
        logger.warning(
            "tracing_disabled",
            reason="OTLP collector unreachable at startup",
            endpoint=endpoint,
            hint="Start Jaeger or set TRACING_ENABLED=false to remove this warning",
        )
        return

    try:
        from opentelemetry import trace
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
    except ImportError as e:
        logger.warning("tracing_setup_skip", error=str(e))
        return

    resource = Resource.create({"service.name": getattr(settings, "otel_service_name", "ai_engine")})
    provider = TracerProvider(resource=resource)
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(provider)
    global _tracer
    _tracer = trace.get_tracer("ai_engine", "0.1.0")
    logger.info("tracing_initialized", endpoint=endpoint)

    if app is not None:
        FastAPIInstrumentor.instrument_app(app)
        logger.info("tracing_instrumented", message="FastAPI instrumented")


def get_tracer():
    """Return the global tracer, or None if tracing is disabled."""
    return _tracer


@contextmanager
def span(name: str, attributes: dict | None = None) -> Generator:
    """Context manager for a child span. No-op if tracer is None."""
    if _tracer is None:
        yield
        return
    with _tracer.start_as_current_span(name) as span_obj:
        if attributes:
            for k, v in attributes.items():
                if v is not None:
                    span_obj.set_attribute(k, str(v) if not isinstance(v, (int, float, bool)) else v)
        yield span_obj
