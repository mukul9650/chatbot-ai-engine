"""Embed chunks, upsert to vector store."""

from app.db.session import get_session
from app.llm.embeddings import embed_texts
from app.services.retrieval import PgVectorStore


async def embed_and_upsert(tenant_id: str, bot_id: str, source_id: str, chunks: list[str]) -> None:
    if not chunks:
        return
    embeddings, _tokens = await embed_texts(chunks)
    async with get_session() as session:
        store = PgVectorStore(session)
        await store.delete_by_source(tenant_id=tenant_id, bot_id=bot_id, source_id=source_id)
        await store.insert_many([
            {"tenant_id": tenant_id, "bot_id": bot_id, "source_id": source_id, "content": c, "embedding": e}
            for c, e in zip(chunks, embeddings)
        ])
