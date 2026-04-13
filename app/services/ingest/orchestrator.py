"""Entry: schedule sync vs async, update status."""

from dataclasses import dataclass
from urllib.parse import urlparse

import httpx

from app.config import settings
from app.db.session import get_session
from app.db.repositories.ingestion_job_repo import IngestionJobRepository
from app.llm.embeddings import embed_texts
from app.observability.logging import get_logger
from app.services import usage as usage_service
from app.services.retrieval import PgVectorStore
from app.services.ingest.chunker import ChunkWithMeta, chunk_text
from app.services.ingest.enrichment import enrich_batch
from app.services.ingest.parsers.csv_parser import CSVParser
from app.services.ingest.parsers.docx import DOCXParser
from app.services.ingest.parsers.excel import ExcelParser
from app.services.ingest.parsers.json_parser import JSONParser
from app.services.ingest.parsers.markdown import MarkdownParser
from app.services.ingest.parsers.pdf import PDFParser
from app.services.ingest.parsers.xml_parser import XMLParser
from app.services.ingest.parsers.url import URLParser

logger = get_logger(__name__)


async def _invalidate_kb_size_cache(tenant_id: str, bot_id: str) -> None:
    """Clear the Redis-cached KB size so long-context mode re-evaluates after ingest."""
    try:
        from app.db.redis import get_redis
        r = await get_redis()
        await r.delete(f"kb_size:{tenant_id}:{bot_id}")
    except Exception:
        pass


# Extension (lower) -> parser instance for file_url ingest
_PARSERS = {
    ".pdf": PDFParser(),
    ".docx": DOCXParser(),
    ".csv": CSVParser(),
    ".xlsx": ExcelParser(),
    ".json": JSONParser(),
    ".xml": XMLParser(),
    ".md": MarkdownParser(),
    ".markdown": MarkdownParser(),
}


@dataclass
class IngestOrchestratorResult:
    status: str  # ready | accepted
    job_id: str | None
    message: str | None


async def _fetch_file(file_url: str, file_fetch_token: str | None = None) -> bytes | None:
    headers = {}
    if file_fetch_token:
        headers["Authorization"] = f"Bearer {file_fetch_token}"
    try:
        async with httpx.AsyncClient(timeout=60.0, follow_redirects=True) as client:
            r = await client.get(file_url, headers=headers)
            r.raise_for_status()
            return r.content
    except Exception as e:
        logger.warning("ingest_fetch_failed", file_url=file_url, error=str(e))
        return None


async def _record_embedding_usage(
    tenant_id: str, bot_id: str, source_id: str, tokens: int,
) -> None:
    if tokens <= 0:
        return
    await usage_service.record(
        tenant_id=tenant_id,
        bot_id=bot_id,
        session_id=None,
        model=settings.embedding_model,
        input_tokens=tokens,
        output_tokens=0,
        event_type="embedding",
        source_id=source_id,
    )


async def _record_enrichment_usage(
    tenant_id: str, bot_id: str, source_id: str, tokens: int,
) -> None:
    if tokens <= 0:
        return
    approx_input = int(tokens * 0.7)
    approx_output = tokens - approx_input
    await usage_service.record(
        tenant_id=tenant_id,
        bot_id=bot_id,
        session_id=None,
        model=settings.query_rewrite_model,
        input_tokens=approx_input,
        output_tokens=approx_output,
        event_type="enrichment",
        source_id=source_id,
    )


async def _build_and_enrich_rows(
    tenant_id: str,
    bot_id: str,
    source_id: str,
    chunk_objects: list[ChunkWithMeta],
    embeddings: list[list[float]],
    base_meta: dict,
) -> list[dict]:
    """Build chunk rows with parent context, embed, then enrich with LLM."""
    rows = [
        {
            "tenant_id": tenant_id,
            "bot_id": bot_id,
            "source_id": source_id,
            "content": c.content,
            "embedding": e,
            "parent_content": c.parent_content,
            "chunk_index": c.chunk_index,
            "metadata": {
                **base_meta,
                "chunk_index": c.chunk_index,
                "section": c.section,
                "char_start": c.char_start,
                "char_end": c.char_end,
            },
        }
        for c, e in zip(chunk_objects, embeddings)
    ]
    try:
        rows, enrich_tokens = await enrich_batch(rows)
        await _record_enrichment_usage(tenant_id, bot_id, source_id, enrich_tokens)
    except Exception as exc:
        logger.warning("enrichment_failed", error=str(exc))
    return rows


async def run(
    tenant_id: str,
    bot_id: str,
    source_id: str,
    source_type: str,
    file_url: str | None = None,
    content: str | None = None,
    file_fetch_token: str | None = None,
) -> IngestOrchestratorResult:
    # 1) file_url: fetch file, parse by extension, chunk, embed, upsert
    if file_url:
        logger.info("ingest_start", source_id=source_id, path="file_url", file_url=file_url)
        raw = await _fetch_file(file_url, file_fetch_token)
        if raw is None:
            return IngestOrchestratorResult(status="accepted", job_id=None, message="Failed to fetch file")
        path = urlparse(file_url).path.lower()
        text = None
        for ext, parser in _PARSERS.items():
            if path.endswith(ext):
                text = await parser.parse(file_url, raw)
                break
        if text is None:
            text = raw.decode("utf-8", errors="replace")
        if not text.strip():
            logger.info("ingest_no_text", source_id=source_id)
            return IngestOrchestratorResult(status="ready", job_id=None, message="No text extracted")
        chunk_objects = chunk_text(text)
        if not chunk_objects:
            return IngestOrchestratorResult(status="ready", job_id=None, message="No chunks")
        logger.info("ingest_chunks", source_id=source_id, chunk_count=len(chunk_objects))
        embeddings, embed_tokens = await embed_texts([c.content for c in chunk_objects])
        await _record_embedding_usage(tenant_id, bot_id, source_id, embed_tokens)
        filename = path.split("/")[-1] if path else None
        base_meta = {"source_type": source_type}
        if filename:
            base_meta["filename"] = filename
        rows = await _build_and_enrich_rows(tenant_id, bot_id, source_id, chunk_objects, embeddings, base_meta)
        async with get_session() as session:
            store = PgVectorStore(session)
            await store.delete_by_source(tenant_id=tenant_id, bot_id=bot_id, source_id=source_id)
            await store.insert_many(rows)
        await _invalidate_kb_size_cache(tenant_id, bot_id)
        logger.info("ingest_done", source_id=source_id, status="ready", chunks_upserted=len(chunk_objects))
        return IngestOrchestratorResult(status="ready", job_id=None, message=None)

    # 2) source_type url + content (URL string): fetch URL, extract text, chunk, embed, upsert
    if source_type == "url" and content and content.strip().startswith(("http://", "https://")):
        logger.info("ingest_start", source_id=source_id, path="url", url=content.strip()[:80])
        try:
            url_parser = URLParser()
            text = await url_parser.parse(content.strip(), None)
        except Exception as e:
            logger.warning("ingest_url_fetch_failed", source_id=source_id, error=str(e))
            return IngestOrchestratorResult(status="accepted", job_id=None, message=f"Failed to fetch URL: {e}")
        if not text or not text.strip():
            logger.info("ingest_no_text", source_id=source_id)
            return IngestOrchestratorResult(status="ready", job_id=None, message="No text extracted from URL")
        chunk_objects = chunk_text(text)
        if not chunk_objects:
            return IngestOrchestratorResult(status="ready", job_id=None, message="No chunks")
        logger.info("ingest_chunks", source_id=source_id, chunk_count=len(chunk_objects))
        embeddings, embed_tokens = await embed_texts([c.content for c in chunk_objects])
        await _record_embedding_usage(tenant_id, bot_id, source_id, embed_tokens)
        base_meta = {"source_type": "url", "url": content.strip()}
        rows = await _build_and_enrich_rows(tenant_id, bot_id, source_id, chunk_objects, embeddings, base_meta)
        async with get_session() as session:
            store = PgVectorStore(session)
            await store.delete_by_source(tenant_id=tenant_id, bot_id=bot_id, source_id=source_id)
            await store.insert_many(rows)
        await _invalidate_kb_size_cache(tenant_id, bot_id)
        logger.info("ingest_done", source_id=source_id, status="ready", chunks_upserted=len(chunk_objects))
        return IngestOrchestratorResult(status="ready", job_id=None, message=None)

    # 3) content: chunk and embed (inline text)
    if content:
        logger.info("ingest_start", source_id=source_id, path="content", content_len=len(content or ""))
        chunk_objects = chunk_text(content) if content.strip() else []
        if not chunk_objects:
            chunk_objects = [ChunkWithMeta(content=content[:500], chunk_index=0, section=None, char_start=0, char_end=min(500, len(content)))]
        embeddings, embed_tokens = await embed_texts([c.content for c in chunk_objects])
        await _record_embedding_usage(tenant_id, bot_id, source_id, embed_tokens)
        base_meta = {"source_type": source_type}
        rows = await _build_and_enrich_rows(tenant_id, bot_id, source_id, chunk_objects, embeddings, base_meta)
        async with get_session() as session:
            store = PgVectorStore(session)
            await store.delete_by_source(tenant_id=tenant_id, bot_id=bot_id, source_id=source_id)
            await store.insert_many(rows)
        await _invalidate_kb_size_cache(tenant_id, bot_id)
        logger.info("ingest_done", source_id=source_id, status="ready", chunks_upserted=len(chunk_objects))
        return IngestOrchestratorResult(status="ready", job_id=None, message=None)

    # 4) No file_url and no content: create job (Celery worker not implemented yet)
    logger.info("ingest_start", source_id=source_id, path="queued", message="No file_url or content; job created, no worker to process")
    async with get_session() as session:
        job_repo = IngestionJobRepository(session)
        job = await job_repo.create(tenant_id=tenant_id, bot_id=bot_id, source_id=source_id, celery_task_id=None)
    return IngestOrchestratorResult(status="accepted", job_id=job.id, message="Job queued")


ingest_orchestrator = type("IngestOrchestrator", (), {"run": run})()
