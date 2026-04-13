"""Notify Node BFF when knowledge source status changes (for real-time WebSocket broadcast)."""

import logging
from typing import Any

import httpx
import jwt as pyjwt

from app.config import settings

logger = logging.getLogger(__name__)

KNOWLEDGE_STATUS_AUD = "internal:knowledge-status"


def _sign_knowledge_status_token(tenant_id: str, agent_id: str, source_id: str, status: str) -> str | None:
    if not settings.internal_jwt_secret:
        return None
    payload: dict[str, Any] = {
        "tenantId": tenant_id,
        "agentId": agent_id,
        "sourceId": source_id,
        "status": status,
        "aud": KNOWLEDGE_STATUS_AUD,
    }
    return pyjwt.encode(
        payload,
        settings.internal_jwt_secret,
        algorithm="HS256",
    )


def notify_knowledge_status_updated(
    tenant_id: str,
    agent_id: str,
    source_id: str,
    status: str,
) -> None:
    """
    Call Node's internal endpoint so it can broadcast to WebSocket clients.
    Fire-and-forget; logs errors but does not raise.
    """
    token = _sign_knowledge_status_token(tenant_id, agent_id, source_id, status)
    if not token:
        logger.debug("notify_node: skipped (no internal_jwt_secret)")
        return
    base = (settings.node_app_url or "").rstrip("/")
    if not base:
        logger.debug("notify_node: skipped (no node_app_url)")
        return
    url = f"{base}/api/v1/internal/knowledge-status-updated"
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.post(url, headers=headers)
            if resp.status_code >= 400:
                logger.warning(
                    "notify_node knowledge-status-updated failed: %s %s",
                    resp.status_code,
                    resp.text[:200],
                )
    except Exception as e:
        logger.warning("notify_node knowledge-status-updated error: %s", e)
