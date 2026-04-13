"""Request-scoped context: tenant + request_id for tracing and multi-tenancy."""

from dataclasses import dataclass
from typing import Optional

from fastapi import Request, Depends

from app.core.tenant import TenantContext
from app.core.security import require_internal_or_embed


@dataclass
class RequestContext:
    """Tenant and request-scoped context for the current request."""

    tenant_id: str
    bot_id: str
    request_id: str
    source_id: Optional[str] = None
    user_id: Optional[str] = None

    @classmethod
    def from_tenant_context(cls, ctx: TenantContext, request_id: str, user_id: Optional[str] = None) -> "RequestContext":
        return cls(
            tenant_id=ctx.tenant_id,
            bot_id=ctx.bot_id,
            request_id=request_id,
            source_id=ctx.source_id,
            user_id=user_id,
        )


async def get_request_context(
    request: Request,
    ctx: TenantContext = Depends(require_internal_or_embed),
) -> RequestContext:
    """Dependency: build RequestContext from auth + request.state.request_id (set by middleware)."""
    request_id = getattr(request.state, "request_id", "")
    return RequestContext.from_tenant_context(ctx, request_id=request_id)
