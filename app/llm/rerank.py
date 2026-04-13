"""Reranker: scores query-chunk relevance using Cohere cross-encoder or LLM fallback.

Supports two modes:
1. Cohere Rerank (preferred): Dedicated cross-encoder (~10x faster and cheaper than LLM).
   Requires COHERE_API_KEY. Typically responds in <200ms.
2. LLM fallback: Uses gpt-4o-mini to batch-score relevance when Cohere is unavailable.

After hybrid retrieval returns ~15 candidates, the reranker scores each
chunk's relevance to the query and returns the top N most relevant ones.
"""

import asyncio
import json

from app.config import settings
from app.llm.client import get_openai_client
from app.observability.logging import get_logger

logger = get_logger(__name__)

_RERANK_SYSTEM = (
    "You are a relevance scorer. Given a user query and numbered passages, "
    "rate each passage's relevance to the query on a scale of 0-10.\n"
    "- 10 = directly answers the query\n"
    "- 7-9 = highly relevant, contains key information\n"
    "- 4-6 = partially relevant\n"
    "- 1-3 = tangentially related\n"
    "- 0 = completely irrelevant\n\n"
    "Return ONLY a JSON array of scores in the same order as the passages.\n"
    "Example: [8, 3, 10, 0, 5]"
)

_LLM_TIMEOUT_SEC = 8.0
_COHERE_TIMEOUT_SEC = 5.0

_cohere_client = None


def _get_cohere_client():
    """Lazy-init singleton Cohere async client."""
    global _cohere_client
    if _cohere_client is None:
        import cohere  # noqa: lazy import to avoid hard dependency when key not set

        _cohere_client = cohere.AsyncClientV2(api_key=settings.cohere_api_key)
    return _cohere_client


def _should_use_cohere() -> bool:
    provider = settings.rerank_provider.lower()
    if provider == "cohere":
        return True
    if provider == "llm":
        return False
    # "auto": use Cohere when key is configured
    return bool(settings.cohere_api_key)


async def _rerank_with_cohere(
    query: str,
    scored_chunks: list,
    final_n: int,
) -> list | None:
    """Rerank using Cohere Rerank v3 cross-encoder.

    Returns None on failure so the caller can fall back to LLM reranking.
    """
    if not settings.cohere_api_key:
        return None

    try:
        client = _get_cohere_client()
        documents = [sc.chunk.content[:500] for sc in scored_chunks]

        resp = await asyncio.wait_for(
            client.rerank(
                model=settings.cohere_rerank_model,
                query=query,
                documents=documents,
                top_n=final_n,
            ),
            timeout=_COHERE_TIMEOUT_SEC,
        )

        reranked = []
        for result in resp.results:
            reranked.append(scored_chunks[result.index])

        logger.debug(
            "cohere_rerank_complete",
            query=query[:80],
            input_count=len(scored_chunks),
            output_count=len(reranked),
            top_scores=[round(r.relevance_score, 3) for r in resp.results[:final_n]],
        )
        return reranked

    except asyncio.TimeoutError:
        logger.warning("cohere_rerank_timeout", query=query[:80])
    except Exception as e:
        logger.warning("cohere_rerank_failed", error=str(e))

    return None


async def _rerank_with_llm(
    query: str,
    scored_chunks: list,
    final_n: int,
) -> list:
    """Batch rerank using LLM (gpt-4o-mini). Scores all chunks in a single API call."""
    passages = []
    for i, sc in enumerate(scored_chunks):
        content = sc.chunk.content[:400]
        passages.append(f"[{i + 1}] {content}")
    passages_text = "\n\n".join(passages)

    try:
        client = get_openai_client()
        resp = await asyncio.wait_for(
            client.chat.completions.create(
                model=settings.rerank_model,
                messages=[
                    {"role": "system", "content": _RERANK_SYSTEM},
                    {"role": "user", "content": f"Query: {query}\n\nPassages:\n{passages_text}\n\nScores:"},
                ],
                max_tokens=100,
                temperature=0.0,
            ),
            timeout=_LLM_TIMEOUT_SEC,
        )
        raw = (resp.choices[0].message.content or "").strip()
        scores = json.loads(raw)

        if not isinstance(scores, list) or len(scores) != len(scored_chunks):
            logger.warning("rerank_score_mismatch", expected=len(scored_chunks), got=len(scores) if isinstance(scores, list) else 0)
            return scored_chunks[:final_n]

        paired = list(zip(scores, scored_chunks))
        paired.sort(key=lambda x: x[0], reverse=True)
        reranked = [sc for _, sc in paired[:final_n]]

        logger.debug(
            "llm_rerank_complete",
            query=query[:80],
            input_count=len(scored_chunks),
            output_count=len(reranked),
            top_scores=[s for s, _ in paired[:final_n]],
        )
        return reranked

    except asyncio.TimeoutError:
        logger.warning("rerank_timeout", query=query[:80])
    except (json.JSONDecodeError, ValueError, TypeError) as e:
        logger.warning("rerank_parse_error", error=str(e))
    except Exception as e:
        logger.warning("rerank_failed", error=str(e))

    return scored_chunks[:final_n]


async def rerank_chunks(
    query: str,
    scored_chunks: list,
    top_n: int | None = None,
) -> list:
    """Rerank chunks by relevance. Tries Cohere first, falls back to LLM.

    Returns top_n most relevant chunks, always returning at least top_n items
    (or all items if fewer than top_n are available).
    """
    final_n = top_n or settings.retrieval_final_k

    if not settings.rerank_enabled or len(scored_chunks) <= final_n:
        return scored_chunks[:final_n]

    if _should_use_cohere():
        result = await _rerank_with_cohere(query, scored_chunks, final_n)
        if result is not None:
            return result
        logger.info("cohere_fallback_to_llm", reason="cohere rerank failed, using LLM")

    return await _rerank_with_llm(query, scored_chunks, final_n)
