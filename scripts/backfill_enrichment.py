"""Backfill title, summary, hypothetical_questions for existing doc_chunks.

Usage:
    cd /var/www/html/chat_bot/ai_engine
    python -m scripts.backfill_enrichment              # all tenants
    python -m scripts.backfill_enrichment --tenant-id <uuid>
    python -m scripts.backfill_enrichment --bot-id <uuid>
    python -m scripts.backfill_enrichment --dry-run    # preview without writing
"""

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import select, update, func

from app.config import settings  # noqa: E402
from app.db.session import get_session, engine  # noqa: E402
from app.db.models.doc_chunk import DocChunk  # noqa: E402
from app.services.ingest.enrichment import enrich_single  # noqa: E402
from app.observability.logging import get_logger  # noqa: E402

logger = get_logger(__name__)

BATCH_SIZE = 20
PARALLEL = 5


async def backfill(
    tenant_id: str | None = None,
    bot_id: str | None = None,
    dry_run: bool = False,
) -> None:
    async with get_session() as session:
        stmt = (
            select(func.count())
            .select_from(DocChunk)
            .where(DocChunk.title.is_(None))
        )
        if tenant_id:
            stmt = stmt.where(DocChunk.tenant_id == tenant_id)
        if bot_id:
            stmt = stmt.where(DocChunk.bot_id == bot_id)
        total = (await session.execute(stmt)).scalar() or 0

    print(f"Found {total} chunks needing enrichment")
    if total == 0 or dry_run:
        return

    processed = 0
    enriched = 0
    failed = 0

    while processed < total:
        async with get_session() as session:
            query = (
                select(DocChunk)
                .where(DocChunk.title.is_(None))
                .order_by(DocChunk.created_at)
                .limit(BATCH_SIZE)
            )
            if tenant_id:
                query = query.where(DocChunk.tenant_id == tenant_id)
            if bot_id:
                query = query.where(DocChunk.bot_id == bot_id)

            result = await session.execute(query)
            chunks = list(result.scalars().all())

            if not chunks:
                break

            tasks = [
                enrich_single(
                    c.content,
                    (c.metadata_ or {}).get("section"),
                )
                for c in chunks
            ]

            for i in range(0, len(tasks), PARALLEL):
                batch_tasks = tasks[i : i + PARALLEL]
                batch_chunks = chunks[i : i + PARALLEL]
                results = await asyncio.gather(*batch_tasks, return_exceptions=True)

                for chunk, enrichment in zip(batch_chunks, results):
                    processed += 1
                    if isinstance(enrichment, Exception):
                        failed += 1
                        logger.warning(
                            "backfill_enrich_failed",
                            chunk_id=chunk.id,
                            error=str(enrichment),
                        )
                        await session.execute(
                            update(DocChunk)
                            .where(DocChunk.id == chunk.id)
                            .values(title="")
                        )
                        continue

                    if enrichment.title or enrichment.summary:
                        enriched += 1
                        await session.execute(
                            update(DocChunk)
                            .where(DocChunk.id == chunk.id)
                            .values(
                                title=enrichment.title or "",
                                summary=enrichment.summary,
                                hypothetical_questions=enrichment.hypothetical_questions,
                            )
                        )
                    else:
                        await session.execute(
                            update(DocChunk)
                            .where(DocChunk.id == chunk.id)
                            .values(title="")
                        )

        print(f"  Progress: {processed}/{total} (enriched={enriched}, failed={failed})")

    print(f"\nDone! Processed={processed}, Enriched={enriched}, Failed={failed}")
    await engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill chunk enrichment")
    parser.add_argument("--tenant-id", type=str, default=None)
    parser.add_argument("--bot-id", type=str, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not settings.openai_api_key:
        print("ERROR: OPENAI_API_KEY not set. Enrichment requires an LLM.")
        sys.exit(1)

    asyncio.run(backfill(
        tenant_id=args.tenant_id,
        bot_id=args.bot_id,
        dry_run=args.dry_run,
    ))


if __name__ == "__main__":
    main()
