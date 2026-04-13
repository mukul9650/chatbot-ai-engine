"""Add content_tsv (tsvector) column + GIN index for hybrid keyword search.

Revision ID: 003
Revises: 002
Create Date: 2026-03-11

Adds a tsvector column to doc_chunks for PostgreSQL full-text search.
Uses 'simple' configuration for language-agnostic tokenization.
Backfills existing rows from the content column.
"""
from typing import Sequence, Union

from alembic import op

revision: str = "003"
down_revision: Union[str, None] = "002"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("ALTER TABLE doc_chunks ADD COLUMN IF NOT EXISTS content_tsv tsvector")
    op.execute(
        "CREATE INDEX IF NOT EXISTS idx_doc_chunks_content_tsv "
        "ON doc_chunks USING gin (content_tsv)"
    )
    op.execute(
        "UPDATE doc_chunks SET content_tsv = to_tsvector('simple', content) "
        "WHERE content_tsv IS NULL"
    )


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS idx_doc_chunks_content_tsv")
    op.execute("ALTER TABLE doc_chunks DROP COLUMN IF EXISTS content_tsv")
