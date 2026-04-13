"""Ingest documents for embeddings: parse → chunk → embed → store in vector DB. Delete embeddings by source."""

import asyncio

from fastapi import APIRouter, Depends, Header

from app.core.exceptions import unauthorized
from app.core.security import require_internal_jwt
from app.core.security.internal_jwt import verify_delete_embeddings_bearer, verify_internal_batch_bearer
from app.core.tenant import TenantContext
from app.db.node_db import update_knowledge_source_status
from app.db.session import get_session
from app.observability.logging import get_logger
from app.schemas.ingest import (
    IngestRequest,
    IngestResponse,
    IngestBatchRequest,
    IngestBatchResponse,
    IngestBatchItem,
    IngestBatchItemResult,
    IngestStatusResponse,
)
from app.services.ingest.orchestrator import run as run_document_ingest
from app.services.notify_node import notify_knowledge_status_updated
from app.services.retrieval import PgVectorStore

router = APIRouter()
logger = get_logger(__name__)

# Max concurrent items processed inside one batch request (tenant-safe, avoids overload)
BATCH_CONCURRENCY = 5


async def require_internal_batch_jwt(authorization: str | None = Header(None)) -> TenantContext:
    """Require Bearer JWT with aud internal:ingest-batch; return TenantContext (tenant_id, bot_id)."""
    ctx = verify_internal_batch_bearer(authorization)
    if ctx is not None:
        return ctx
    raise unauthorized("Invalid or missing Authorization Bearer (ingest-batch JWT)")


async def require_delete_embeddings_jwt(authorization: str | None = Header(None)) -> tuple[str, str]:
    """Require Bearer JWT with aud internal:delete-embeddings; return (tenant_id, bot_id)."""
    out = verify_delete_embeddings_bearer(authorization)
    if out is not None:
        return out
    raise unauthorized("Invalid or missing Authorization Bearer (delete-embeddings JWT)")


def _db_status_from_result(status: str, message: str | None) -> str | None:
    """Map orchestrator result to knowledge_sources.status for Node DB."""
    if status == "ready":
        return "Processed"
    if status == "accepted" and message and "Job queued" not in (message or ""):
        return "Failed"
    return None


@router.post("", response_model=IngestResponse)
async def ingest_document_for_embeddings(
    body: IngestRequest,
    ctx: TenantContext = Depends(require_internal_jwt),
):
    """Accept a document (file_url + file_fetch_token or content), chunk it, embed, and upsert to vector store."""
    result = await run_document_ingest(
        tenant_id=ctx.tenant_id,
        bot_id=ctx.bot_id,
        source_id=body.source_id,
        source_type=body.source_type,
        file_url=body.file_url,
        content=body.content,
        file_fetch_token=body.file_fetch_token,
    )
    logger.info(
        "ingest_result",
        source_id=body.source_id,
        status=result.status,
        job_id=result.job_id,
        message=result.message,
    )
    db_status = _db_status_from_result(result.status, result.message)
    if db_status is not None:
        await update_knowledge_source_status(
            source_id=body.source_id,
            agent_id=ctx.bot_id,
            status=db_status,
        )
        logger.info("ingest_status_updated", source_id=body.source_id, db_status=db_status)
        # Notify Node so it can broadcast to WebSocket clients (real-time status on frontend)
        asyncio.create_task(
            asyncio.to_thread(
                notify_knowledge_status_updated,
                ctx.tenant_id,
                ctx.bot_id,
                body.source_id,
                db_status,
            )
        )
    return IngestResponse(status=result.status, job_id=result.job_id, message=result.message)


@router.post("/batch", response_model=IngestBatchResponse)
async def ingest_batch(
    body: IngestBatchRequest,
    ctx: TenantContext = Depends(require_internal_batch_jwt),
):
    """
    Batch ingest: process N items in one request (tenant from JWT).
    Production: 1 API call for many URLs/documents/text; concurrency-limited inside Python.
    """
    sem = asyncio.Semaphore(BATCH_CONCURRENCY)

    async def process_one(item: IngestBatchItem) -> IngestBatchItemResult:
        async with sem:
            result = await run_document_ingest(
                tenant_id=ctx.tenant_id,
                bot_id=ctx.bot_id,
                source_id=item.source_id,
                source_type=item.source_type,
                file_url=item.file_url,
                content=item.content,
                file_fetch_token=item.file_fetch_token,
            )
            db_status = _db_status_from_result(result.status, result.message)
            if db_status is not None:
                await update_knowledge_source_status(
                    source_id=item.source_id,
                    agent_id=ctx.bot_id,
                    status=db_status,
                )
                asyncio.create_task(
                    asyncio.to_thread(
                        notify_knowledge_status_updated,
                        ctx.tenant_id,
                        ctx.bot_id,
                        item.source_id,
                        db_status,
                    )
                )
            return IngestBatchItemResult(
                source_id=item.source_id,
                status=result.status,
                job_id=result.job_id,
                message=result.message,
            )

    results = await asyncio.gather(
        *[process_one(item) for item in body.items],
        return_exceptions=True,
    )
    out: list[IngestBatchItemResult] = []
    accepted = 0
    for i, r in enumerate(results):
        if isinstance(r, Exception):
            logger.warning("ingest_batch_item_error", source_id=body.items[i].source_id, error=str(r))
            out.append(
                IngestBatchItemResult(
                    source_id=body.items[i].source_id,
                    status="accepted",
                    job_id=None,
                    message=f"Error: {r!s}",
                )
            )
        else:
            out.append(r)
            if r.status in ("ready", "accepted"):
                accepted += 1
    return IngestBatchResponse(accepted=accepted, results=out)


@router.get("/status", response_model=list[IngestStatusResponse])
async def ingest_document_status(
    source_id: str | None = None,
    ctx: TenantContext = Depends(require_internal_jwt),
):
    # TODO: inject ingestion_job_repo and list by tenant_id, bot_id, optional source_id
    return []


@router.delete("/embeddings/{source_id}")
async def delete_embeddings_by_source(
    source_id: str,
    tenant_bot: tuple[str, str] = Depends(require_delete_embeddings_jwt),
):
    """Delete all vector embeddings for the given knowledge source (called by Node when a document is removed)."""
    tenant_id, bot_id = tenant_bot
    async with get_session() as session:
        store = PgVectorStore(session)
        deleted = await store.delete_by_source(tenant_id=tenant_id, bot_id=bot_id, source_id=source_id)
    logger.info("delete_embeddings", source_id=source_id, deleted=deleted)
    return {"deleted": deleted}
