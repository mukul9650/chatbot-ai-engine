"""PgVector implementation of VectorStore with hybrid search support."""

import asyncio

from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.db.repositories.chunk_repo import ChunkRepository, ScoredChunk
from app.services.retrieval.vector_store import VectorStore
from app.services.retrieval.hybrid import (
    reciprocal_rank_fusion,
    mmr_rerank,
    deduplicate_chunks,
)


class PgVectorStore:
    """VectorStore backed by pgvector + tsvector for hybrid retrieval."""

    def __init__(self, session: AsyncSession):
        self._repo = ChunkRepository(session)

    async def similarity_search(
        self,
        tenant_id: str,
        bot_id: str,
        embedding: list[float],
        top_k: int = 5,
        max_distance: float | None = None,
    ) -> list[ScoredChunk]:
        """Pure semantic search (backward-compatible)."""
        return await self._repo.similarity_search(
            tenant_id=tenant_id,
            bot_id=bot_id,
            embedding=embedding,
            top_k=top_k,
            max_distance=max_distance,
        )

    async def keyword_search(
        self,
        tenant_id: str,
        bot_id: str,
        query: str,
        top_k: int = 10,
    ) -> list[ScoredChunk]:
        """Pure keyword/BM25 search."""
        return await self._repo.keyword_search(
            tenant_id=tenant_id,
            bot_id=bot_id,
            query=query,
            top_k=top_k,
        )

    async def hybrid_search(
        self,
        tenant_id: str,
        bot_id: str,
        query: str,
        embedding: list[float],
        top_k: int | None = None,
        max_distance: float | None = None,
        original_query: str | None = None,
    ) -> list[ScoredChunk]:
        """Full hybrid pipeline: semantic + keyword → RRF → dedup → MMR.

        1. Run semantic search (pgvector cosine) and keyword search (tsvector) in parallel
        2. Optionally run keyword search with original query for broader recall (zero LLM cost)
        3. Merge all ranked lists with Reciprocal Rank Fusion
        4. Deduplicate near-identical chunks
        5. Apply MMR for diversity
        """
        candidate_k = top_k or settings.retrieval_candidate_k
        threshold = max_distance or settings.similarity_threshold

        if settings.hybrid_search_enabled:
            tasks = [
                self._repo.similarity_search(
                    tenant_id=tenant_id,
                    bot_id=bot_id,
                    embedding=embedding,
                    top_k=candidate_k,
                    max_distance=threshold,
                ),
                self._repo.keyword_search(
                    tenant_id=tenant_id,
                    bot_id=bot_id,
                    query=query,
                    top_k=candidate_k,
                ),
            ]
            if original_query:
                tasks.append(
                    self._repo.keyword_search(
                        tenant_id=tenant_id,
                        bot_id=bot_id,
                        query=original_query,
                        top_k=candidate_k,
                    )
                )
            results = await asyncio.gather(*tasks)
            semantic_results = results[0]
            keyword_lists = [r for r in results[1:] if r]
        else:
            semantic_results = await self._repo.similarity_search(
                tenant_id=tenant_id,
                bot_id=bot_id,
                embedding=embedding,
                top_k=candidate_k,
                max_distance=threshold,
            )
            keyword_lists = []

        ranked_lists = [semantic_results] + keyword_lists
        non_empty = [r for r in ranked_lists if r]
        if len(non_empty) > 1:
            merged = reciprocal_rank_fusion(*non_empty)
        elif non_empty:
            merged = non_empty[0]
        else:
            merged = []

        deduped = deduplicate_chunks(merged)

        final = mmr_rerank(
            query_embedding=embedding,
            scored_chunks=deduped,
            top_n=candidate_k,
        )

        return final

    async def count_chunks(self, tenant_id: str, bot_id: str) -> int:
        """Return total chunk count for a bot."""
        return await self._repo.count_chunks(tenant_id, bot_id)

    async def get_all_content(
        self,
        tenant_id: str,
        bot_id: str,
        max_chars: int = 120_000,
    ) -> tuple[str, int]:
        """Get all KB content ordered by chunk index, up to max_chars.

        Returns (assembled_content, total_kb_chars).
        Used by long-context fallback to inject the entire KB when it fits.
        """
        return await self._repo.get_all_content_ordered(tenant_id, bot_id, max_chars)

    async def delete_by_source(self, tenant_id: str, bot_id: str, source_id: str) -> int:
        return await self._repo.delete_by_source(
            tenant_id=tenant_id,
            bot_id=bot_id,
            source_id=source_id,
        )

    async def insert_many(self, rows: list[dict]) -> None:
        await self._repo.insert_many(rows)
