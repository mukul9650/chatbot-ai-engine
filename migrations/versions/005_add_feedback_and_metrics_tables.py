"""Add chat_feedback and retrieval_metrics tables.

Revision ID: 005
Revises: 004
Create Date: 2026-03-11
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "005"
down_revision: Union[str, None] = "004"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("""
        CREATE TABLE IF NOT EXISTS chat_feedback (
            id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            tenant_id UUID NOT NULL,
            bot_id UUID NOT NULL,
            session_id VARCHAR(255),
            message_id VARCHAR(255),
            rating INTEGER NOT NULL,
            query TEXT,
            response TEXT,
            source_chunk_ids JSONB,
            comment TEXT,
            created_at TIMESTAMPTZ DEFAULT now(),
            updated_at TIMESTAMPTZ
        )
    """)
    op.execute("CREATE INDEX IF NOT EXISTS idx_chat_feedback_tenant ON chat_feedback (tenant_id, bot_id)")

    op.execute("""
        CREATE TABLE IF NOT EXISTS retrieval_metrics (
            id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            tenant_id UUID NOT NULL,
            bot_id UUID NOT NULL,
            session_id VARCHAR(255),
            query TEXT NOT NULL,
            rewritten_query TEXT,
            intent VARCHAR(50),
            num_candidates INTEGER,
            num_after_rerank INTEGER,
            top_similarity DOUBLE PRECISION,
            avg_similarity DOUBLE PRECISION,
            retrieval_latency_ms DOUBLE PRECISION,
            rerank_latency_ms DOUBLE PRECISION,
            total_latency_ms DOUBLE PRECISION,
            chunk_ids JSONB,
            created_at TIMESTAMPTZ DEFAULT now(),
            updated_at TIMESTAMPTZ
        )
    """)
    op.execute("CREATE INDEX IF NOT EXISTS idx_retrieval_metrics_tenant ON retrieval_metrics (tenant_id, bot_id)")


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS retrieval_metrics")
    op.execute("DROP TABLE IF EXISTS chat_feedback")
