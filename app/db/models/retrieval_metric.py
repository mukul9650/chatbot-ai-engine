"""Retrieval quality metrics — tracks per-query retrieval performance."""

from sqlalchemy import String, Integer, Float, Text
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, TimestampMixin, UUIDMixin


class RetrievalMetric(Base, UUIDMixin, TimestampMixin):
    __tablename__ = "retrieval_metrics"

    tenant_id: Mapped[str] = mapped_column(UUID(as_uuid=False), nullable=False, index=True)
    bot_id: Mapped[str] = mapped_column(UUID(as_uuid=False), nullable=False, index=True)
    session_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    query: Mapped[str] = mapped_column(Text, nullable=False)
    rewritten_query: Mapped[str | None] = mapped_column(Text, nullable=True)
    intent: Mapped[str | None] = mapped_column(String(50), nullable=True)
    num_candidates: Mapped[int | None] = mapped_column(Integer, nullable=True)
    num_after_rerank: Mapped[int | None] = mapped_column(Integer, nullable=True)
    top_similarity: Mapped[float | None] = mapped_column(Float, nullable=True)
    avg_similarity: Mapped[float | None] = mapped_column(Float, nullable=True)
    retrieval_latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    rerank_latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    total_latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    chunk_ids: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
