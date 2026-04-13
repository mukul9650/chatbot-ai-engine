"""Embed token resolution (query/header -> tenant context).

Embed tokens are short-lived JWTs issued by the Node BFF for direct
AI engine access (e.g. from an embedded widget that calls the AI
engine without proxying through Node). The token is signed with the
same INTERNAL_JWT_SECRET used for Node<->Python internal calls.
"""

import jwt as pyjwt
from fastapi import Request

from app.config import settings
from app.core.tenant import TenantContext

EMBED_AUD = "embed:widget"


async def resolve_embed_token(request: Request) -> TenantContext | None:
    """Resolve embed token from query or header; return TenantContext or None."""
    token = request.query_params.get("token") or request.headers.get("X-Embed-Token")
    if not token or not settings.internal_jwt_secret:
        return None
    try:
        payload = pyjwt.decode(
            token,
            settings.internal_jwt_secret,
            algorithms=["HS256"],
            audience=EMBED_AUD,
        )
        tenant_id = payload.get("tenant_id")
        bot_id = payload.get("bot_id")
        if not tenant_id or not bot_id:
            return None
        return TenantContext(tenant_id=tenant_id, bot_id=bot_id)
    except pyjwt.PyJWTError:
        return None
