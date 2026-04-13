"""Request logging, timing, error capture, X-Request-ID propagation."""

import time
import uuid
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

from app.observability.logging import get_logger
from app.observability.metrics import record_request

logger = get_logger(__name__)


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        request_id = request.headers.get("x-request-id") or str(uuid.uuid4())
        request.state.request_id = request_id
        start = time.perf_counter()
        try:
            response = await call_next(request)
            duration = time.perf_counter() - start
            response.headers["X-Request-ID"] = request_id
            record_request(request.method, request.url.path, response.status_code, duration)
            logger.info(
                "request",
                request_id=request_id,
                method=request.method,
                path=request.url.path,
                status=response.status_code,
                duration_ms=round(duration * 1000, 2),
            )
            return response
        except Exception as e:
            duration = time.perf_counter() - start
            logger.exception("request_error", request_id=request_id, path=request.url.path, error=str(e))
            raise


def request_logging_middleware(app):
    return RequestLoggingMiddleware(app)
