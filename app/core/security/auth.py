"""Unified auth: internal JWT or embed token -> TenantContext."""

from fastapi import Request

from app.core.exceptions import unauthorized
from app.core.tenant import TenantContext

from app.core.security.internal_jwt import verify_internal_bearer
from app.core.security.embed_token import resolve_embed_token


async def require_internal_or_embed(request: Request) -> TenantContext:
    """Accept either internal Bearer JWT or valid embed token."""
    auth_header = request.headers.get("Authorization")
    ctx = verify_internal_bearer(auth_header)
    if ctx is not None:
        return ctx
    ctx = await resolve_embed_token(request)
    if ctx:
        return ctx
    raise unauthorized()
