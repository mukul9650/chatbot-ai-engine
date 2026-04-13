"""doc_chunks (pgvector + tsvector for hybrid search + parent-child chunking + enrichment)."""

from sqlalchemy import Text, Index, Integer
from sqlalchemy.dialects.postgresql import UUID, JSONB, TSVECTOR
from sqlalchemy.orm import Mapped, mapped_column
from pgvector.sqlalchemy import Vector

from app.db.base import Base, TimestampMixin, UUIDMixin


class DocChunk(Base, UUIDMixin, TimestampMixin):
    __tablename__ = "doc_chunks"

    tenant_id: Mapped[str] = mapped_column(UUID(as_uuid=False), nullable=False, index=True)
    bot_id: Mapped[str] = mapped_column(UUID(as_uuid=False), nullable=False, index=True)
    source_id: Mapped[str] = mapped_column(UUID(as_uuid=False), nullable=False, index=True)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[list[float] | None] = mapped_column(Vector(1536), nullable=True)  # type: ignore
    content_tsv: Mapped[None] = mapped_column(TSVECTOR, nullable=True)  # type: ignore
    metadata_: Mapped[dict | None] = mapped_column("metadata", JSONB, nullable=True)

    # Parent-child chunking: store surrounding context for expansion
    parent_content: Mapped[str | None] = mapped_column(Text, nullable=True)
    chunk_index: Mapped[int | None] = mapped_column(Integer, nullable=True)

    # Chunk enrichment: LLM-generated title, summary, hypothetical questions
    title: Mapped[str | None] = mapped_column(Text, nullable=True)
    summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    hypothetical_questions: Mapped[str | None] = mapped_column(Text, nullable=True)

    __table_args__ = (
        Index("idx_doc_chunks_content_tsv", "content_tsv", postgresql_using="gin"),
    )
