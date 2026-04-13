# AI Engine — How the Architecture Works (Step by Step)

This doc explains **how a request flows through the app** and **what each folder is for**, so you can follow the code path from HTTP to database/LLM and back.

---

## 1. When the app starts

```
main.py  →  creates FastAPI app
         →  registers lifespan (app/lifespan.py)
         →  adds RequestLoggingMiddleware (observability)
         →  mounts API router at /api/v1
```

**lifespan.py** runs once at startup and shutdown:

- **Startup:** Prometheus placeholder, then **DB init** (`init_db()` creates tables), then log "lifespan_started".
- **Shutdown:** **Close DB** (`close_db()` disposes the engine), then log "lifespan_stopped".

So: **main.py** = “wire the app”; **lifespan.py** = “startup and shutdown logic”.

---

## 2. When a request arrives (e.g. POST /api/v1/chat)

Request path:

```
HTTP Request
    →  RequestLoggingMiddleware   (assigns request_id, logs, metrics)
    →  FastAPI router
    →  /api/v1  →  api/v1/router.py  →  /chat  →  api/v1/chat.py
```

So the **entry point** for “chat” is **api/v1/chat.py**. That’s the **API layer**: it only handles HTTP (body, response, status codes).

---

## 3. API layer (api/)

- **api/v1/router.py** — Aggregates all v1 routes: health, ingest, chat, embed, tools, usage.
- **api/v1/chat.py** — Defines `POST /chat`:
  - Uses **Depends(require_internal_or_embed)** → that runs **before** the route handler.
  - Validates **body** with **schemas.chat.ChatRequest**.
  - Calls **services.chat.chat_service.run(tenant_id, bot_id, message, ...)**.
  - Returns **ChatResponse** (reply, session_id, sources).

So: **API = HTTP only**. No business logic here; it only:
- Runs **auth** (via Depends),
- Validates input (schemas),
- Calls **services**,
- Shapes the response.

**api/deps.py** — Central place for **dependency injection** used by routes:
- Re-exports **require_internal_jwt**, **require_internal_or_embed**, **TenantContext**, **pagination**.
- Routes can do `Depends(require_internal_or_embed)` or `Depends(require_internal_jwt)` and get a **TenantContext** (tenant_id, bot_id).

---

## 4. Auth and tenant (core/security, core/tenant, core/context)

Before the route handler runs, FastAPI runs the **dependencies**:

1. **require_internal_or_embed** (core/security/auth.py):
   - Tries **Authorization: Bearer** (internal JWT) first; if valid → returns **TenantContext(tenant_id, bot_id, source_id)**.
   - Else tries **embed token** (query or header); if valid → returns **TenantContext**.
   - Otherwise → **401 Unauthorized**.

2. **TenantContext** (core/tenant.py) — Just a small object: `tenant_id`, `bot_id`, `source_id`. Every protected route gets this so the rest of the app **always knows who the request is for**.

3. **RequestContext** (core/context.py) — Optional: extends tenant with **request_id** (from middleware) and **user_id**. Used when you need tracing or per-request context; routes can use **Depends(get_request_context)** if they need it.

So: **core/security** = “who is this request?”; **core/tenant** = “which tenant/bot”; **core/context** = “request-scoped context for logging/tracing”.

---

## 5. Services layer (services/)

The **business logic** lives here. API calls **services**, services **never** import from api.

Example: **services/chat.py**

- **run(tenant_id, bot_id, message, session_id, stream)**:
  1. Opens a **DB session** (`get_session()`).
  2. Builds a **vector store** (**PgVectorStore(session)**) — abstraction over “where we store/search vectors”.
  3. **Embed** the user message (**llm.embeddings.embed_single**).
  4. **Similarity search** in the vector store for that **tenant_id + bot_id** → get relevant chunks (RAG context).
  5. Load **tools** for that bot (**tool_registry.get_tools_for_bot**), inject **SearchTool** with the same vector store.
  6. Build **system + user messages**, call **llm.agent.run_agent** (LLM + tools).
  7. Return **ChatResult** (reply, session_id, sources).

So: **services/chat** = “orchestrate RAG + tools + LLM for one chat request”. It uses:
- **db** (session, vector store backed by DB),
- **llm** (embeddings, agent, tools),
- **services/retrieval** (vector store interface).

Other services:

- **services/ingest/** — Ingest documents: orchestrator, parsers, chunker, embed_upsert (writes to vector store).
- **services/retrieval/** — **VectorStore** interface + **PgVectorStore** implementation. Chat and ingest use this so you can swap the vector backend later.
- **services/streaming/** — Placeholder for future streaming/SSE so it doesn’t clutter chat.py.

---

## 6. Data layer (db/)

- **db/session.py** — Creates the **async SQLAlchemy engine and session factory**. Exposes **get_session()** (context manager), **init_db()**, **close_db()** (used in lifespan).
- **db/models/** — SQLAlchemy models (e.g. **DocChunk**, **UsageEvent**, **IngestionJob**). Define tables and columns.
- **db/repositories/** — **One class per “table” or aggregate** (e.g. **ChunkRepository**). They do **all** SQL/vector operations:
  - **similarity_search**, **delete_by_source**, **insert_many** for chunks.
  - Services **never** write raw SQL; they call **repositories** or **vector store** (which uses repositories under the hood).

So: **db** = “how we talk to the database”. **Repositories** = “data access”; **models** = “shape of data”.

---

## 7. LLM layer (llm/)

- **llm/client.py** — **get_openai_client()** returns the OpenAI (or Azure) client. Single place for “which LLM API”.
- **llm/embeddings.py** — **embed_texts**, **embed_single** (with **retry + circuit breaker**).
- **llm/chat.py** — **chat_completion** (with **retry + circuit breaker + fallback**). Used by the agent.
- **llm/agent.py** — **run_agent**: loop “LLM → maybe tool calls → run tools → LLM again” until done.
- **llm/tools/** — Tools the agent can call (search, calculator, custom, etc.). **SearchTool** uses the **VectorStore** to search chunks for the current tenant/bot.
- **llm/resilience/** — **retry** (exponential backoff, timeout), **circuit_breaker**, **fallback**. So one provider outage doesn’t cascade; chat can return a “temporarily unavailable” message.

So: **llm** = “call external AI and tools in a resilient way”. Services call **llm**; **llm** does not know about HTTP or tenants (tenant_id/bot_id are passed in by services).

---

## 8. Config and schemas

- **config/** — **settings** (from env, Pydantic), **constants**. Used everywhere (DB URL, API keys, limits).
- **schemas/** — Pydantic models for **request/response** (e.g. **ChatRequest**, **ChatResponse**). Used by the **API** layer for validation and serialization.

---

## 9. Observability

- **observability/logging.py** — Structured logger.
- **observability/metrics.py** — Placeholder for Prometheus/statsd (e.g. request count, latency).
- **observability/middleware.py** — **RequestLoggingMiddleware**: sets **request.state.request_id**, logs each request, records metrics.
- **observability/tracing.py** — Placeholder for distributed tracing.

---

## 10. Workers (async jobs)

- **workers/celery_app.py** — Celery app (e.g. Redis broker).
- **workers/tasks/ingest.py** — **ingest_document_task**: long-running ingestion (parse, chunk, embed, write to vector store). The **API** can enqueue this instead of doing ingest in the request.

So: **API** = fast response; **workers** = heavy work in the background. Same **services/ingest** and **vector store** can be used from both.

---

## End-to-end flow (one chat request)

1. **HTTP** `POST /api/v1/chat` with **Authorization: Bearer** (internal JWT) or embed token.
2. **Middleware** sets **request_id**, logs.
3. **Router** sends request to **api/v1/chat.chat**.
4. **Depends(require_internal_or_embed)** runs → returns **TenantContext(tenant_id, bot_id)** or 401.
5. **chat** handler validates body with **ChatRequest**, then calls **services.chat.chat_service.run(tenant_id, bot_id, message, ...)**.
6. **Chat service**:
   - Gets a DB session, builds **PgVectorStore(session)**.
   - Embeds the message (**llm/embeddings**), runs **vector_store.similarity_search(tenant_id, bot_id, embedding)** → RAG chunks.
   - Gets tools, injects **SearchTool** with same vector store, builds messages, calls **llm.agent.run_agent**.
   - **run_agent** uses **llm.chat.chat_completion** (with retry/circuit/fallback) and runs tools; returns reply.
7. Service returns **ChatResult**; route returns **ChatResponse**.
8. Middleware logs and records metrics.

So: **Request → API (auth + schema) → Service (orchestration) → DB/VectorStore + LLM → Response.**

---

## Folder summary (who does what)

| Folder           | Role |
|-----------------|------|
| **main.py**      | Create app, mount router, middleware, lifespan. |
| **lifespan.py**  | Startup (DB init, metrics placeholder), shutdown (close DB). |
| **api/**         | HTTP only: routes, deps (auth re-exports), schemas for I/O. |
| **core/**        | Auth (security), tenant context, request context, rate limit, exceptions. |
| **services/**    | Business logic: chat, ingest, retrieval (vector store), streaming placeholder. |
| **db/**          | Session, models, repositories (all DB and vector access). |
| **llm/**         | Client, embeddings, chat completion, agent, tools, resilience. |
| **config/**      | Settings and constants. |
| **schemas/**     | Request/response validation (API boundary). |
| **observability/** | Logging, metrics, middleware, tracing. |
| **workers/**     | Celery tasks (e.g. ingest) so API stays non-blocking. |

Multi-tenancy: **tenant_id** and **bot_id** come from **auth** (headers or embed token), are carried in **TenantContext**, and every DB/vector/tool call is scoped to that **tenant_id + bot_id** so one tenant never sees another’s data.
