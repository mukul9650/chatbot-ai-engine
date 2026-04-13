"""Add parent-child chunking + enrichment columns to doc_chunks.

Revision ID: 004
Revises: 003
Create Date: 2026-03-11

Adds:
  - parent_content: surrounding context for parent-child retrieval
  - chunk_index: position within source for ordering
  - title: LLM-generated chunk title
  - summary: LLM-generated chunk summary
  - hypothetical_questions: LLM-generated questions this chunk answers
"""
from typing import Sequence, Union

from alembic import op

revision: str = "004"
down_revision: Union[str, None] = "003"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("ALTER TABLE doc_chunks ADD COLUMN IF NOT EXISTS parent_content TEXT")
    op.execute("ALTER TABLE doc_chunks ADD COLUMN IF NOT EXISTS chunk_index INTEGER")
    op.execute("ALTER TABLE doc_chunks ADD COLUMN IF NOT EXISTS title TEXT")
    op.execute("ALTER TABLE doc_chunks ADD COLUMN IF NOT EXISTS summary TEXT")
    op.execute("ALTER TABLE doc_chunks ADD COLUMN IF NOT EXISTS hypothetical_questions TEXT")


def downgrade() -> None:
    op.execute("ALTER TABLE doc_chunks DROP COLUMN IF EXISTS hypothetical_questions")
    op.execute("ALTER TABLE doc_chunks DROP COLUMN IF EXISTS summary")
    op.execute("ALTER TABLE doc_chunks DROP COLUMN IF EXISTS title")
    op.execute("ALTER TABLE doc_chunks DROP COLUMN IF EXISTS chunk_index")
    op.execute("ALTER TABLE doc_chunks DROP COLUMN IF EXISTS parent_content")
