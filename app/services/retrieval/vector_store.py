"""Vector store abstraction for retrieval (tenant-scoped)."""

from typing import Protocol, runtime_checkable


@runtime_checkable
class VectorStore(Protocol):
    """Interface for tenant-scoped vector search and upserts. Implementations: pgvector, etc."""

    async def similarity_search(
        self,
        tenant_id: str,
        bot_id: str,
        embedding: list[float],
        top_k: int = 5,
        max_distance: float | None = None,
    ) -> list:
        """Return top_k chunks by cosine similarity, filtered by max_distance.
        Items are ScoredChunk with .chunk (.content, .embedding) and .distance/.similarity."""
        ...

    async def hybrid_search(
        self,
        tenant_id: str,
        bot_id: str,
        query: str,
        embedding: list[float],
        top_k: int | None = None,
        max_distance: float | None = None,
    ) -> list:
        """Full hybrid pipeline: semantic + keyword → RRF → dedup → MMR."""
        ...

    async def delete_by_source(self, tenant_id: str, bot_id: str, source_id: str) -> int:
        """Delete all chunks for the given source; return count deleted."""
        ...

    async def insert_many(self, rows: list[dict]) -> None:
        """Insert chunks. Each row: tenant_id, bot_id, source_id, content, embedding?, metadata?."""
        ...
