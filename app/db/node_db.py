"""Update knowledge_sources.status when ingest completes. Uses same DB as ai_engine (DATABASE_URL)."""

import logging

from sqlalchemy import text

from app.db.session import engine

logger = logging.getLogger(__name__)

# Prisma table knowledge_sources: id, "agentId", type, content, metadata, status, "createdAt", "updatedAt"
UPDATE_STATUS_SQL = text('''
    UPDATE knowledge_sources
    SET status = :status, "updatedAt" = CURRENT_TIMESTAMP
    WHERE id = :source_id AND "agentId" = :agent_id
''')


async def update_knowledge_source_status(
    source_id: str,
    agent_id: str,
    status: str,
) -> None:
    """Set knowledge_sources.status. status should be 'Processed' or 'Failed'. Uses DATABASE_URL."""
    try:
        async with engine.begin() as conn:
            await conn.execute(
                UPDATE_STATUS_SQL,
                {"status": status, "source_id": source_id, "agent_id": agent_id},
            )
    except Exception as e:
        logger.warning("update knowledge_sources status failed: %s", e)
