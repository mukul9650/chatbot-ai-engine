"""Pydantic Settings for env and validation."""

from urllib.parse import quote_plus

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Database. Use __PASSWORD__ in URL and set DATABASE_PASSWORD so special chars (@, #) work
    database_url: str = "postgresql+asyncpg://localhost/ai_engine"
    database_password: str | None = None  # optional; if set, replaces __PASSWORD__ in database_url

    @model_validator(mode="after")
    def inject_database_password(self) -> "Settings":
        if self.database_password is not None and "__PASSWORD__" in self.database_url:
            self.database_url = self.database_url.replace(
                "__PASSWORD__", quote_plus(self.database_password), 1
            )
        return self

    # Server
    port: int = 8000

    # Auth (Node <-> Python). JWT only; same secret as Node INTERNAL_JWT_SECRET.
    internal_jwt_secret: str = ""

    # Node BFF base URL (for callbacks, e.g. knowledge-status-updated). Same as Node APP_URL / API.
    node_app_url: str = "http://localhost:3001"

    # LLM
    openai_api_key: str = ""
    anthropic_api_key: str = ""

    # Redis (use DB 1 for ai_engine; leave 0 for other apps)
    redis_url: str = "redis://localhost:6379/1"

    # Embedding
    embedding_model: str = "text-embedding-3-small"
    embedding_dimension: int = 1536

    # Ingest: sync vs async threshold (bytes), ~2MB default
    ingest_sync_max_bytes: int = 2 * 1024 * 1024

    # Chunking (semantic): target size in chars, overlap, hard max
    chunk_target_size: int = 512
    chunk_overlap: int = 80
    chunk_max_size: int = 800
    boilerplate_min_chunk_len: int = 50

    # ── Retrieval pipeline ──────────────────────────────────────────
    # Cost tier: "premium" | "standard" | "basic" (query-time costs per message)
    #   premium  = intent + rewrite + rerank  (~$0.00087/msg)
    #   standard = intent(cached) + rewrite   (~$0.00054/msg)
    #   basic    = no extra LLM calls          (~$0.00042/msg)
    # Note: chunk_enrichment_enabled is a separate ingest-time cost, not per-message.
    rag_cost_tier: str = "standard"

    # Similarity threshold (cosine distance). 0 = identical, 2 = opposite. Filters very weak matches.
    # Generous threshold lets more candidates through; reranking/MMR prune later.
    similarity_threshold: float = 0.85

    # Initial retrieval: fetch more candidates, then rerank down
    retrieval_candidate_k: int = 20
    retrieval_final_k: int = 8

    # Hybrid search: combine semantic (pgvector) + keyword (tsvector) — FREE, no LLM cost
    hybrid_search_enabled: bool = True
    hybrid_semantic_weight: float = 0.7
    hybrid_keyword_weight: float = 0.3
    rrf_k: int = 60  # Reciprocal Rank Fusion constant

    # MMR (Maximal Marginal Relevance) for result diversity — FREE, pure computation
    mmr_enabled: bool = True
    mmr_lambda: float = 0.7  # 1.0 = pure relevance, 0.0 = pure diversity

    # Query rewriting: LLM rewrite using chat history — ~$0.00006/msg
    query_rewrite_enabled: bool = True
    query_rewrite_model: str = "gpt-4o-mini"

    # Chunk enrichment at ingest time: LLM-generated title, summary, hypothetical questions
    # Improves retrieval recall significantly. Cost: ~$0.0001 per chunk (one-time at ingest).
    chunk_enrichment_enabled: bool = True

    # Reranking: LLM scoring after retrieval — ~$0.00033/msg (most expensive extra)
    rerank_enabled: bool = False  # default off; set to True or use rag_cost_tier=premium
    rerank_model: str = "gpt-4o-mini"
    rerank_provider: str = "auto"  # "cohere", "llm", or "auto" (cohere if key set, else llm)

    # Cohere Rerank (cross-encoder, ~10x faster and cheaper than LLM rerank)
    cohere_api_key: str = ""
    cohere_rerank_model: str = "rerank-v3.5"

    # Context window budget (tokens) — how much RAG context to inject into the system prompt
    # gpt-4o-mini has 128k context; generous budget ensures facts aren't truncated.
    context_budget_tokens: int = 4000

    # ── Agentic RAG ───────────────────────────────────────────────
    # Maximum tool-call rounds the agent may take per request
    agent_max_tool_rounds: int = 5

    # Long-context fallback: if the entire knowledge base fits within this many
    # tokens, inject it directly into the system prompt instead of using RAG.
    # Only for tiny KBs (e.g. 5-page FAQ). Larger KBs must use agentic RAG
    # search so the LLM can find specific facts rather than scanning a wall of text.
    # Set to 0 to disable.
    long_context_kb_threshold_tokens: int = 15_000  # ~60k chars. Small KBs are cheaper to inject once than to search via multi-round agentic RAG

    # ── Model cost guard ─────────────────────────────────────────
    # Auto-remap expensive legacy models to cheaper equivalents.
    # Set to false via MODEL_GUARD_ENABLED=false to allow any model.
    model_guard_enabled: bool = False
    # What to replace gpt-4 legacy with. Options: gpt-4o-mini (cheapest), gpt-4o, gpt-4.1
    model_guard_replacement: str = "gpt-4o-mini"

    # Per-tenant daily spend cap (USD). 0 = unlimited.
    # When exceeded, chat returns a polite "over budget" message instead of calling the LLM.
    daily_spend_cap_usd: float = 5.0

    # ── Rate limiting (Redis-backed sliding window) ───────────────
    rate_limit_window_sec: int = 60
    rate_limit_default_max: int = 100
    rate_limit_chat_max: int = 60

    # ── Response cache (Redis) ─────────────────────────────────────
    response_cache_enabled: bool = True
    response_cache_ttl_sec: int = 120  # Only cache non-streaming; key = hash(message + bot_id)

    # ── Connection timeouts ────────────────────────────────────────
    db_pool_size: int = 5
    db_max_overflow: int = 10
    db_pool_timeout_sec: float = 30.0
    redis_max_connections: int = 20
    redis_socket_timeout_sec: float = 10.0
    redis_socket_connect_timeout_sec: float = 5.0
    openai_timeout_sec: float = 60.0
    anthropic_timeout_sec: float = 60.0

    # ── Observability ─────────────────────────────────────────────
    metrics_enabled: bool = True  # Prometheus /metrics
    tracing_enabled: bool = False  # OpenTelemetry OTLP (set OTEL_EXPORTER_OTLP_ENDPOINT to enable)
    otel_service_name: str = "ai_engine"

    # CORS – comma-separated origins or ["*"] for dev
    cors_origins: list[str] = ["http://localhost:3001", "http://localhost:4200"]

    # Logging
    log_level: str = "INFO"


settings = Settings()
