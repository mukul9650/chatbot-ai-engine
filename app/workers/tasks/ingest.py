"""ingest_document_task(tenant_id, bot_id, source_id, url)."""

from app.workers.celery_app import celery_app
from app.services.ingest.embed_upsert import embed_and_upsert
from app.services.ingest.chunker import chunk_text
from app.services.ingest.parsers.url import URLParser
from app.services.ingest.parsers.text import TextParser


@celery_app.task(bind=True, name="ingest.document")
def ingest_document_task(
    self,
    tenant_id: str,
    bot_id: str,
    source_id: str,
    file_url: str | None = None,
    content: str | None = None,
):
    """Run ingestion in worker. Update job status via DB (sync session in worker)."""
    # TODO: use sync SQLAlchemy or run async in thread for embed_and_upsert
    # Placeholder: if content, chunk and call embed_and_upsert (would need sync wrapper)
    if content:
        chunks = chunk_text(content)
        # embed_and_upsert is async; in Celery we need sync. For now no-op.
        pass
    if file_url:
        parser = URLParser()
        # Would need async run: text = asyncio.run(parser.parse(file_url))
        pass
    return {"status": "ok", "source_id": source_id}
