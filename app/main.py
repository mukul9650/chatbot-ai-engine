"""FastAPI app, middleware wiring. Lifespan in app.lifespan."""

import structlog
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from sqlalchemy import text

from app.api.v1.router import api_router
from app.config import settings
from app.db.session import engine
from app.lifespan import lifespan
from app.observability.middleware import RequestLoggingMiddleware
from app.observability.metrics import get_metrics_output
from app.observability.tracing import setup_tracing

logger = structlog.get_logger(__name__)

app = FastAPI(
    title="AI Engine",
    description="Multi-tenant RAG AI engine for SaaS chatbot",
    version="0.1.0",
    lifespan=lifespan,
    docs_url="/docs" if settings.log_level == "DEBUG" else None,
    redoc_url=None,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-Request-ID", "X-Embed-Token"],
)

app.add_middleware(RequestLoggingMiddleware)
app.include_router(api_router, prefix="/api/v1")


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.error("unhandled_exception", path=request.url.path, method=request.method, error=str(exc))
    return JSONResponse(
        status_code=500,
        content={"code": "internal_error", "message": "An internal error occurred."},
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={"code": "validation_error", "message": "Invalid request parameters.", "details": exc.errors()},
    )


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/metrics")
async def metrics():
    """Prometheus scrape endpoint. 404 when metrics_enabled=False."""
    if not settings.metrics_enabled:
        return Response(status_code=404)
    body, content_type = get_metrics_output()
    return Response(content=body, media_type=content_type)


# OpenTelemetry: instrument after app is built (so middleware/router are visible)
setup_tracing(app)


@app.get("/ready")
async def ready():
    checks: dict[str, str] = {}
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        checks["database"] = "ok"
    except Exception as exc:
        logger.error("readiness_check_failed", component="database", error=str(exc))
        checks["database"] = "unavailable"
        return JSONResponse({"status": "not_ready", "checks": checks}, status_code=503)
    return {"status": "ready", "checks": checks}
