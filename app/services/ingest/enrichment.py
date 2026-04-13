"""Chunk enrichment: generate title, summary, and hypothetical questions per chunk.

Run at ingest time. Enriched fields improve retrieval recall because:
- title: matches when users ask for topics by name
- summary: matches broader semantic queries
- hypothetical_questions: matches the exact phrasing users would use to find this info
"""

import asyncio
import json
from dataclasses import dataclass

from app.config import settings
from app.llm.client import get_openai_client
from app.observability.logging import get_logger

logger = get_logger(__name__)

_ENRICH_SYSTEM = (
    "You enrich document chunks for a search system. Given a chunk of text, generate:\n"
    "1. title: A short descriptive title (5-10 words)\n"
    "2. summary: A 1-sentence summary of the key information\n"
    "3. questions: 2-3 questions this chunk could answer (from a user's perspective)\n\n"
    "Return ONLY valid JSON:\n"
    '{\"title\": \"...\", \"summary\": \"...\", \"questions\": [\"...\", \"...\"]}'
)

_TIMEOUT_SEC = 10.0
_BATCH_SIZE = 5


@dataclass
class ChunkEnrichment:
    title: str | None = None
    summary: str | None = None
    hypothetical_questions: str | None = None
    tokens_used: int = 0


async def enrich_single(content: str, section: str | None = None) -> ChunkEnrichment:
    """Enrich a single chunk with LLM-generated metadata."""
    if not content.strip() or len(content.strip()) < 30:
        return ChunkEnrichment()

    context = content[:600]
    if section:
        context = f"[Section: {section}]\n{context}"

    try:
        client = get_openai_client()
        resp = await asyncio.wait_for(
            client.chat.completions.create(
                model=settings.query_rewrite_model,
                messages=[
                    {"role": "system", "content": _ENRICH_SYSTEM},
                    {"role": "user", "content": context},
                ],
                max_tokens=150,
                temperature=0.0,
            ),
            timeout=_TIMEOUT_SEC,
        )

        usage = resp.usage
        tokens_used = 0
        if usage:
            tokens_used = (getattr(usage, "prompt_tokens", 0) or 0) + (getattr(usage, "completion_tokens", 0) or 0)

        raw = (resp.choices[0].message.content or "").strip()
        if raw.startswith("```"):
            raw = raw.strip("`").strip()
            if raw.startswith("json"):
                raw = raw[4:].strip()

        data = json.loads(raw)
        questions = data.get("questions", [])
        questions_str = "\n".join(questions) if isinstance(questions, list) else str(questions)

        return ChunkEnrichment(
            title=data.get("title"),
            summary=data.get("summary"),
            hypothetical_questions=questions_str,
            tokens_used=tokens_used,
        )
    except Exception as e:
        logger.debug("enrich_failed", error=str(e), content=content[:50])
        return ChunkEnrichment()


async def enrich_batch(chunks: list[dict]) -> tuple[list[dict], int]:
    """Enrich a batch of chunk dicts. Returns (enriched_chunks, total_tokens_used)."""
    if not settings.chunk_enrichment_enabled:
        return chunks, 0

    total_tokens = 0
    results = []
    for i in range(0, len(chunks), _BATCH_SIZE):
        batch = chunks[i:i + _BATCH_SIZE]
        tasks = [
            enrich_single(
                c.get("content", ""),
                (c.get("metadata") or {}).get("section"),
            )
            for c in batch
        ]
        enrichments = await asyncio.gather(*tasks, return_exceptions=True)

        for chunk, enrichment in zip(batch, enrichments):
            if isinstance(enrichment, Exception):
                results.append(chunk)
                continue
            total_tokens += enrichment.tokens_used
            chunk["title"] = enrichment.title
            chunk["summary"] = enrichment.summary
            chunk["hypothetical_questions"] = enrichment.hypothetical_questions
            results.append(chunk)

    return results, total_tokens
