"""GET /embed/config (widget config)."""

from fastapi import APIRouter, Depends, HTTPException, Request

from app.core.security.embed_token import resolve_embed_token
from app.schemas.embed import EmbedConfigResponse
from app.services.embed_config import embed_config_service

router = APIRouter()


@router.get("/config", response_model=EmbedConfigResponse)
async def embed_config(request: Request):
    token = request.query_params.get("token") or request.headers.get("X-Embed-Token")
    if not token:
        raise HTTPException(status_code=401, detail="Embed token required")
    ctx = await resolve_embed_token(token)
    if not ctx:
        raise HTTPException(status_code=401, detail="Invalid embed token")
    result = await embed_config_service.get_config(token=token)
    return EmbedConfigResponse(bot_name=result.bot_name, theme=result.theme, placeholder=result.placeholder)
