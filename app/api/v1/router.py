"""Aggregates all v1 routes."""

from fastapi import APIRouter

from app.api.v1 import health, ingest, chat, embed_config, tools, usage, feedback

api_router = APIRouter()

api_router.include_router(health.router, tags=["health"])
api_router.include_router(ingest.router, prefix="/documents/ingest", tags=["documents-ingest"])
api_router.include_router(chat.router, prefix="/chat", tags=["chat"])
api_router.include_router(embed_config.router, prefix="/embed", tags=["embed"])
api_router.include_router(tools.router, prefix="/tools", tags=["tools"])
api_router.include_router(usage.router, prefix="/usage", tags=["usage"])
api_router.include_router(feedback.router, prefix="/feedback", tags=["feedback"])
