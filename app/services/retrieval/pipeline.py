"""Full retrieval pipeline: rewrite → embed → hybrid search → rerank → parent-expand → budget.

Standalone module called by SearchTool (agentic path) and any component that needs
the full retrieval stack without coupling to the chat service.
"""

import asyncio
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from app.config import settings
from app.llm.embeddings import embed_single
from app.llm.rewrite import rewrite_query
from app.llm.rerank import rerank_chunks
from app.services import usage as usage_service
from app.observability.logging import get_logger
from app.observability.metrics import record_retrieval_latency, record_rerank_latency

if TYPE_CHECKING:
    from app.services.retrieval.pgvector_store import PgVectorStore

logger = get_logger(__name__)

_RETRIEVE_TIMEOUT_SEC = 20.0


@dataclass
class RetrievalResult:
    scored_chunks: list = field(default_factory=list)
    context: str = ""
    search_query: str = ""
    num_candidates: int = 0
    num_final: int = 0
    retrieval_ms: float = 0.0
    rerank_ms: float = 0.0


def tier_allows(feature: str, tier_override: str | None = None) -> bool:
    """Return True if the cost tier enables the given feature.

    basic    → no extra LLM calls
    standard → rewrite only
    premium  → rewrite + rerank
    """
    tier = (tier_override or settings.rag_cost_tier).lower()
    if tier == "basic":
        return False
    if tier == "standard":
        return feature in ("rewrite",)
    return True  # premium


def build_context_from_chunks(scored_chunks: list, budget_tokens: int | None = None) -> str:
    """Assemble structured context string with titles, sources, and parent-expanded content.

    Each chunk is formatted with its enriched title and source metadata so the LLM
    can quickly identify what each block covers and attribute its answers.
    """
    budget = budget_tokens or settings.context_budget_tokens
    char_budget = budget * 4  # ~4 chars per token for English

    parts: list[str] = []
    used = 0
    for sc in scored_chunks:
        content = getattr(sc.chunk, "_expanded_content", None) or sc.chunk.content

        header_parts: list[str] = []
        if getattr(sc.chunk, "title", None):
            header_parts.append(sc.chunk.title.strip())
        meta = getattr(sc.chunk, "metadata_", None) or {}
        source = meta.get("url") or meta.get("filename") or meta.get("section")
        if source:
            header_parts.append(f"Source: {source}")

        if header_parts:
            block = f"[{' | '.join(header_parts)}]\n{content}"
        else:
            block = content

        if used + len(block) > char_budget:
            remaining = char_budget - used
            if remaining > 100:
                parts.append(block[:remaining])
            break
        parts.append(block)
        used += len(block) + 6  # separator overhead

    return "\n\n---\n\n".join(parts)


async def full_retrieve(
    vector_store: "PgVectorStore",
    tenant_id: str,
    bot_id: str,
    query: str,
    chat_history: list[dict] | None = None,
    top_k: int | None = None,
    rag_cost_tier: str | None = None,
    session_id: str | None = None,
    budget_tokens: int | None = None,
) -> RetrievalResult:
    """Run the complete retrieval pipeline with a hard timeout.

    Stages:
      1. Query rewriting (standard/premium — resolves pronouns/references)
      2. Embedding (text-embedding-3-small)
      3. Hybrid search (pgvector cosine + tsvector BM25 → RRF → dedup → MMR)
      4. Reranking (Cohere cross-encoder or LLM fallback — premium only)
      5. Parent-child expansion (attach surrounding chunk context)
      6. Context budget assembly (token-limited string for LLM)

    Never raises — returns empty RetrievalResult on timeout or any error.
    """
    try:
        return await asyncio.wait_for(
            _retrieve_inner(
                vector_store, tenant_id, bot_id, query,
                chat_history, top_k, rag_cost_tier, session_id, budget_tokens,
            ),
            timeout=_RETRIEVE_TIMEOUT_SEC,
        )
    except asyncio.TimeoutError:
        logger.warning("retrieve_timeout", tenant_id=tenant_id, bot_id=bot_id,
                       timeout=_RETRIEVE_TIMEOUT_SEC, query=query[:80])
        return RetrievalResult(search_query=query)
    except Exception as exc:
        logger.error("retrieve_failed", tenant_id=tenant_id, bot_id=bot_id,
                     error=str(exc)[:200], query=query[:80])
        return RetrievalResult(search_query=query)


async def _retrieve_inner(
    vector_store: "PgVectorStore",
    tenant_id: str,
    bot_id: str,
    query: str,
    chat_history: list[dict] | None,
    top_k: int | None,
    rag_cost_tier: str | None,
    session_id: str | None,
    budget_tokens: int | None,
) -> RetrievalResult:
    retrieval_start = time.monotonic()
    final_k = top_k or settings.retrieval_final_k

    # ── Stage 1: Query rewriting ─────────────────────────────────
    search_query = query
    rewrite_tokens = 0
    if tier_allows("rewrite", rag_cost_tier) and settings.query_rewrite_enabled:
        search_query, rewrite_tokens = await rewrite_query(query, chat_history)

    if rewrite_tokens > 0:
        await usage_service.record(
            tenant_id=tenant_id, bot_id=bot_id, session_id=session_id,
            model=settings.query_rewrite_model,
            input_tokens=rewrite_tokens, output_tokens=0,
            event_type="query_rewrite",
        )

    # ── Stage 2: Embedding ───────────────────────────────────────
    try:
        embedding, _embed_tokens = await embed_single(search_query)
    except Exception as exc:
        logger.warning("embed_failed_in_pipeline", error=str(exc)[:200])
        return RetrievalResult(search_query=search_query)

    # ── Stage 3: Hybrid search (parallel vector + keyword → RRF → dedup → MMR) ──
    # Pass the original query alongside the rewritten one so keyword search covers
    # both the user's original terms AND the rewriter's expanded terms — zero LLM cost.
    candidates = await vector_store.hybrid_search(
        tenant_id=tenant_id,
        bot_id=bot_id,
        query=search_query,
        embedding=embedding,
        max_distance=settings.similarity_threshold,
        original_query=query if search_query != query else None,
    )

    retrieval_ms = round((time.monotonic() - retrieval_start) * 1000, 1)
    record_retrieval_latency(retrieval_ms / 1000.0)

    if not candidates:
        return RetrievalResult(
            search_query=search_query,
            retrieval_ms=retrieval_ms,
        )

    # ── Stage 4: Reranking (premium tier) ───────────────────────
    rerank_start = time.monotonic()
    if tier_allows("rerank", rag_cost_tier) and settings.rerank_enabled:
        reranked = await rerank_chunks(
            query=search_query,
            scored_chunks=candidates,
            top_n=final_k,
        )
    else:
        reranked = candidates[:final_k]
    rerank_ms = round((time.monotonic() - rerank_start) * 1000, 1)
    record_rerank_latency(rerank_ms / 1000.0)

    # ── Stage 5: Parent-child expansion ─────────────────────────
    for sc in reranked:
        sc.chunk._expanded_content = sc.chunk.parent_content or sc.chunk.content

    # ── Stage 6: Context budget assembly ────────────────────────
    context = build_context_from_chunks(reranked, budget_tokens)

    logger.debug(
        "retrieve_pipeline_complete",
        tenant_id=tenant_id,
        bot_id=bot_id,
        query=query[:80],
        search_query=search_query[:80] if search_query != query else None,
        num_candidates=len(candidates),
        num_final=len(reranked),
        retrieval_ms=retrieval_ms,
        rerank_ms=rerank_ms,
    )

    return RetrievalResult(
        scored_chunks=reranked,
        context=context,
        search_query=search_query,
        num_candidates=len(candidates),
        num_final=len(reranked),
        retrieval_ms=retrieval_ms,
        rerank_ms=rerank_ms,
    )
