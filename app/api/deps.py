"""API-layer dependency injection: auth, tenant context, pagination."""

from fastapi import Query

from app.core.tenant import TenantContext, get_tenant_context
from app.core.security import require_internal_jwt, require_internal_or_embed

__all__ = [
    "TenantContext",
    "get_tenant_context",
    "require_internal_jwt",
    "require_internal_or_embed",
    "pagination",
]


def pagination(limit: int = Query(20, ge=1, le=100), offset: int = Query(0, ge=0)) -> tuple[int, int]:
    """Pagination query params; use in API routes."""
    return limit, offset
