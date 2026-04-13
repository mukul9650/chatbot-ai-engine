"""Add event_type, cost_usd, source_id to usage_events.

Revision ID: 006
Revises: 005
Create Date: 2026-03-25
"""
from typing import Sequence, Union

from alembic import op

revision: str = "006"
down_revision: Union[str, None] = "005"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("ALTER TABLE usage_events ADD COLUMN IF NOT EXISTS event_type VARCHAR(32) NOT NULL DEFAULT 'chat'")
    op.execute("ALTER TABLE usage_events ADD COLUMN IF NOT EXISTS cost_usd DOUBLE PRECISION")
    op.execute("ALTER TABLE usage_events ADD COLUMN IF NOT EXISTS source_id VARCHAR(255)")
    op.execute("CREATE INDEX IF NOT EXISTS idx_usage_events_type ON usage_events (event_type)")
    op.execute("CREATE INDEX IF NOT EXISTS idx_usage_events_created ON usage_events (created_at)")


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS idx_usage_events_created")
    op.execute("DROP INDEX IF EXISTS idx_usage_events_type")
    op.execute("ALTER TABLE usage_events DROP COLUMN IF EXISTS source_id")
    op.execute("ALTER TABLE usage_events DROP COLUMN IF EXISTS cost_usd")
    op.execute("ALTER TABLE usage_events DROP COLUMN IF EXISTS event_type")
