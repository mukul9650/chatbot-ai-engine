"""CRUD + vector search + keyword search (tenant/bot scoped)."""

from dataclasses import dataclass

from sqlalchemy import select, delete, func, text, cast, Text
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models.doc_chunk import DocChunk


def _sanitize_text_for_db(text_val: str) -> str:
    """Remove null bytes and ensure valid UTF-8 so PostgreSQL TEXT accepts it."""
    if not text_val:
        return text_val
    s = text_val.replace("\x00", " ")
    return s.encode("utf-8", errors="replace").decode("utf-8")


@dataclass
class ScoredChunk:
    """A DocChunk with its cosine distance score (0 = identical, 2 = opposite)."""
    chunk: DocChunk
    distance: float

    @property
    def similarity(self) -> float:
        """Convert cosine distance to a 0-1 similarity score."""
        return max(0.0, 1.0 - self.distance)


class ChunkRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def similarity_search(
        self,
        tenant_id: str,
        bot_id: str,
        embedding: list[float],
        top_k: int = 5,
        max_distance: float | None = None,
    ) -> list[ScoredChunk]:
        """Semantic search using pgvector cosine distance."""
        distance_expr = DocChunk.embedding.cosine_distance(embedding)

        stmt = (
            select(DocChunk, distance_expr.label("distance"))
            .where(DocChunk.tenant_id == tenant_id, DocChunk.bot_id == bot_id)
        )

        if max_distance is not None:
            stmt = stmt.where(distance_expr <= max_distance)

        stmt = stmt.order_by(distance_expr).limit(top_k)

        result = await self.session.execute(stmt)
        rows = result.all()
        return [ScoredChunk(chunk=row[0], distance=float(row[1])) for row in rows]

    async def keyword_search(
        self,
        tenant_id: str,
        bot_id: str,
        query: str,
        top_k: int = 10,
    ) -> list[ScoredChunk]:
        """Full-text keyword search using PostgreSQL tsvector/tsquery.

        Uses 'simple' config for language-agnostic tokenization.
        Falls back gracefully if content_tsv column doesn't exist yet.
        """
        try:
            tsquery = func.plainto_tsquery("simple", query)
            rank_expr = func.ts_rank(DocChunk.content_tsv, tsquery)

            stmt = (
                select(DocChunk, rank_expr.label("rank"))
                .where(
                    DocChunk.tenant_id == tenant_id,
                    DocChunk.bot_id == bot_id,
                    DocChunk.content_tsv.op("@@")(tsquery),
                )
                .order_by(rank_expr.desc())
                .limit(top_k)
            )

            result = await self.session.execute(stmt)
            rows = result.all()
            if not rows:
                return []

            max_rank = max(float(r[1]) for r in rows) or 1.0
            return [
                ScoredChunk(
                    chunk=row[0],
                    distance=1.0 - (float(row[1]) / max_rank) * 0.5,
                )
                for row in rows
            ]
        except Exception:
            return []

    async def delete_by_source(self, tenant_id: str, bot_id: str, source_id: str) -> int:
        stmt = delete(DocChunk).where(
            DocChunk.tenant_id == tenant_id,
            DocChunk.bot_id == bot_id,
            DocChunk.source_id == source_id,
        )
        result = await self.session.execute(stmt)
        return result.rowcount or 0

    async def count_chunks(self, tenant_id: str, bot_id: str) -> int:
        """Return total chunk count for a bot (used for long-context KB size detection)."""
        stmt = select(func.count()).where(
            DocChunk.tenant_id == tenant_id,
            DocChunk.bot_id == bot_id,
        )
        result = await self.session.execute(stmt)
        return result.scalar() or 0

    async def get_all_content_ordered(
        self,
        tenant_id: str,
        bot_id: str,
        max_chars: int = 120_000,
    ) -> tuple[str, int]:
        """Fetch all chunks ordered by index up to max_chars for long-context injection.

        Returns (assembled_content, total_chars_in_kb).
        total_chars is the full KB size even if content is truncated to max_chars.
        Bails early (returns empty) if the KB exceeds max_chars to avoid
        fetching thousands of rows that won't be used.
        """
        stmt_size = select(func.sum(func.length(DocChunk.content))).where(
            DocChunk.tenant_id == tenant_id,
            DocChunk.bot_id == bot_id,
        )
        size_result = await self.session.execute(stmt_size)
        total_chars: int = size_result.scalar() or 0

        if total_chars > max_chars:
            return "", total_chars

        stmt = (
            select(DocChunk.content, DocChunk.chunk_index, DocChunk.title)
            .where(
                DocChunk.tenant_id == tenant_id,
                DocChunk.bot_id == bot_id,
            )
            .order_by(DocChunk.chunk_index.asc().nullslast())
        )
        result = await self.session.execute(stmt)
        rows = result.all()

        parts: list[str] = []
        used = 0
        for content, _, title in rows:
            if not content:
                continue
            block = f"[{title.strip()}]\n{content}" if title else content
            if used + len(block) > max_chars:
                break
            parts.append(block)
            used += len(block) + 2

        return "\n\n".join(parts), total_chars

    async def insert_many(self, rows: list[dict]) -> None:
        for r in rows:
            content = r.get("content") or ""
            if isinstance(content, str):
                content = _sanitize_text_for_db(content)

            # Build searchable text: content + enrichment for better tsvector matching
            search_parts = [content]
            if r.get("title"):
                search_parts.append(r["title"])
            if r.get("hypothetical_questions"):
                search_parts.append(r["hypothetical_questions"])
            search_text = " ".join(search_parts)

            parent = r.get("parent_content")
            if isinstance(parent, str):
                parent = _sanitize_text_for_db(parent)

            chunk = DocChunk(
                tenant_id=r["tenant_id"],
                bot_id=r["bot_id"],
                source_id=r["source_id"],
                content=content,
                embedding=r.get("embedding"),
                content_tsv=func.to_tsvector("simple", search_text) if search_text else None,
                metadata_=r.get("metadata"),
                parent_content=parent,
                chunk_index=r.get("chunk_index"),
                title=r.get("title"),
                summary=r.get("summary"),
                hypothetical_questions=r.get("hypothetical_questions"),
            )
            self.session.add(chunk)
        await self.session.flush()
