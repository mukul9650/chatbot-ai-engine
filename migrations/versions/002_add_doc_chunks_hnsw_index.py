"""Add HNSW index on doc_chunks.embedding for low-latency similarity search.

Revision ID: 002
Revises: 001
Create Date: 2025-02-20

Without this index, similarity search (ORDER BY embedding <=> $1) does a sequential
scan over all rows matching tenant_id/bot_id; with HNSW, search is approximate
nearest-neighbor and scales to millions of chunks with low latency.
"""
from typing import Sequence, Union

from alembic import op

revision: str = "002"
down_revision: Union[str, None] = "001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # HNSW index for cosine distance (<=>); used by similarity_search in chunk_repo.
    # For zero-downtime on large tables, run manually: CREATE INDEX CONCURRENTLY ...
    op.execute(
        "CREATE INDEX IF NOT EXISTS idx_doc_chunks_embedding_hnsw "
        "ON doc_chunks USING hnsw (embedding vector_cosine_ops)"
    )


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS idx_doc_chunks_embedding_hnsw")
