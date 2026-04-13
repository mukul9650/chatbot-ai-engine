"""SearchTool — full retrieval pipeline exposed as an LLM-callable tool.

The agent calls this when it decides it needs information from the knowledge base.
Internally runs: rewrite → embed → hybrid search → rerank → parent-expand → budget.

Accumulates sources across multiple calls within one agent turn so citations
can be attached to the final response.
"""

import asyncio
from typing import Any

from app.config import settings
from app.llm.tools.base import BaseTool
from app.observability.logging import get_logger

logger = get_logger(__name__)

_MAX_SEARCH_CALLS = 5  # hard cap; agent system prompt allows 3, this is the safety net


class SearchTool(BaseTool):
    name = "search"
    description = (
        "Search the knowledge base for relevant information. "
        "Use this whenever you need factual details, product information, policies, "
        "people (CEO, founders, team), pricing, procedures, or any other information "
        "from uploaded documents. You MUST call this before saying you don't have "
        "information. If the first search returns incomplete results, call search again "
        "with different keywords (e.g. try the person's name, product name, or topic "
        "directly). Up to 3 searches per response. "
        "IMPORTANT: each call should query ONE topic only. For multi-topic questions "
        "(e.g. 'tell me about X and Y'), make separate search calls for X and Y."
    )
    parameters = {
        "query": {
            "type": "string",
            "description": (
                "A clear, specific search query. Use explicit nouns and keywords. "
                "Avoid pronouns like 'it', 'this', 'that'. "
                "For people: use their name or role (e.g. 'CEO founder managing director'). "
                "For products: use the product name directly. "
                "If a previous search missed, try DIFFERENT keywords."
            ),
        }
    }

    def __init__(
        self,
        vector_store: Any = None,
        tenant_id: str = "",
        bot_id: str = "",
        embed_fn: Any = None,
        rag_cost_tier: str | None = None,
        session_id: str | None = None,
    ) -> None:
        self._vector_store = vector_store
        self._tenant_id = tenant_id
        self._bot_id = bot_id
        self._embed_fn = embed_fn
        self._rag_cost_tier = rag_cost_tier
        self._session_id = session_id
        self._all_scored_chunks: list = []
        self._call_count = 0
        # The agent may issue multiple search tool calls in the same round.
        # SQLAlchemy AsyncSession is not concurrency-safe, so we serialize
        # retrieval calls to avoid "concurrent operations not permitted".
        self._run_lock = asyncio.Lock()

    async def run(self, query: str, **kwargs: Any) -> str:
        """Execute the full retrieval pipeline and return formatted context.

        Called by the agent loop each time the LLM invokes the search tool.
        Results are accumulated internally for source citation via get_sources().
        """
        async with self._run_lock:
            if not self._embed_fn or not self._vector_store:
                return "Search is not available in this context."

            if self._call_count >= _MAX_SEARCH_CALLS:
                logger.warning(
                    "search_tool_call_limit",
                    tenant_id=self._tenant_id,
                    bot_id=self._bot_id,
                    limit=_MAX_SEARCH_CALLS,
                )
                return "Search limit reached for this response."

            self._call_count += 1

            logger.debug(
                "search_tool_called",
                tenant_id=self._tenant_id,
                bot_id=self._bot_id,
                query=query[:100],
                call_number=self._call_count,
            )

            from app.services.retrieval.pipeline import full_retrieve

            result = await full_retrieve(
                vector_store=self._vector_store,
                tenant_id=self._tenant_id,
                bot_id=self._bot_id,
                query=query,
                top_k=settings.retrieval_final_k,
                rag_cost_tier=self._rag_cost_tier,
                session_id=self._session_id,
                budget_tokens=settings.context_budget_tokens,
            )

            if not result.scored_chunks:
                logger.debug("search_tool_no_results", query=query[:100])
                return "No relevant information found for this query."

            seen_ids = {sc.chunk.id for sc in self._all_scored_chunks}
            for sc in result.scored_chunks:
                if sc.chunk.id not in seen_ids:
                    self._all_scored_chunks.append(sc)
                    seen_ids.add(sc.chunk.id)

            logger.debug(
                "search_tool_result",
                query=query[:100],
                rewritten_query=result.search_query[:100] if result.search_query != query else None,
                num_chunks=len(result.scored_chunks),
                retrieval_ms=result.retrieval_ms,
                rerank_ms=result.rerank_ms,
            )

            return result.context

    def get_sources(self) -> list[dict] | None:
        """Return deduplicated top-5 sources from all search calls (for response citation)."""
        if not self._all_scored_chunks:
            return None
        sources = []
        for sc in self._all_scored_chunks[:5]:
            chunk = sc.chunk
            meta = chunk.metadata_ or {}
            sources.append({
                "chunk_id": chunk.id,
                "content": chunk.content[:200],
                "section": meta.get("section"),
                "filename": meta.get("filename"),
                "similarity": round(sc.similarity, 3),
            })
        return sources

    @property
    def call_count(self) -> int:
        return self._call_count
