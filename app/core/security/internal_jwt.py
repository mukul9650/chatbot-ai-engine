"""Verify internal JWT from Node (Authorization: Bearer)."""

from fastapi import Header
import jwt as pyjwt

from app.config import settings
from app.core.exceptions import unauthorized
from app.core.tenant import TenantContext

INGEST_AUD = "internal:ingest"
INGEST_BATCH_AUD = "internal:ingest-batch"
DELETE_EMBEDDINGS_AUD = "internal:delete-embeddings"
CHAT_AUD = "internal:chat"


ALLOWED_AUDIENCES = [INGEST_AUD, CHAT_AUD]


def verify_internal_bearer(authorization: str | None) -> TenantContext | None:
    """Verify Bearer token and return TenantContext from claims, or None if invalid/missing."""
    if not authorization or not authorization.startswith("Bearer "):
        return None
    token = authorization[7:].strip()
    if not settings.internal_jwt_secret or not token:
        return None
    for aud in ALLOWED_AUDIENCES:
        try:
            payload = pyjwt.decode(
                token,
                settings.internal_jwt_secret,
                algorithms=["HS256"],
                audience=aud,
            )
            return TenantContext(
                tenant_id=payload["tenant_id"],
                bot_id=payload["bot_id"],
                source_id=payload.get("source_id"),
            )
        except pyjwt.InvalidAudienceError:
            continue
        except (pyjwt.PyJWTError, KeyError):
            return None
    return None


def verify_internal_batch_bearer(authorization: str | None) -> TenantContext | None:
    """Verify Bearer token for batch ingest; return TenantContext(tenant_id, bot_id, source_id=None)."""
    if not authorization or not authorization.startswith("Bearer "):
        return None
    token = authorization[7:].strip()
    if not settings.internal_jwt_secret or not token:
        return None
    try:
        payload = pyjwt.decode(
            token,
            settings.internal_jwt_secret,
            algorithms=["HS256"],
            audience=INGEST_BATCH_AUD,
        )
        return TenantContext(
            tenant_id=payload["tenant_id"],
            bot_id=payload["bot_id"],
            source_id=None,
        )
    except (pyjwt.PyJWTError, KeyError):
        return None


def verify_delete_embeddings_bearer(authorization: str | None) -> tuple[str, str] | None:
    """Verify Bearer token for delete-embeddings; return (tenant_id, bot_id) or None."""
    if not authorization or not authorization.startswith("Bearer "):
        return None
    token = authorization[7:].strip()
    if not settings.internal_jwt_secret or not token:
        return None
    try:
        payload = pyjwt.decode(
            token,
            settings.internal_jwt_secret,
            algorithms=["HS256"],
            audience=DELETE_EMBEDDINGS_AUD,
        )
        return (payload["tenant_id"], payload["bot_id"])
    except (pyjwt.PyJWTError, KeyError):
        return None


async def require_internal_jwt(
    authorization: str | None = Header(None),
) -> TenantContext:
    """Accept internal calls with Bearer JWT (ingest or status); verify with internal_jwt_secret."""
    ctx = verify_internal_bearer(authorization)
    if ctx is not None:
        return ctx
    raise unauthorized("Invalid or missing Authorization Bearer (ingest JWT)")
