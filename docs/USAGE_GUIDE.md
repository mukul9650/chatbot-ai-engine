# How to Use This Folder Structure to the Full Extent

This guide shows how to run the AI Engine, where to add or change code, and how to follow the architecture so the project stays maintainable.

---

## 1. Quick start

### What to run when

| Goal | What to run | When |
|------|-------------|------|
| **API only (development)** | `./scripts/run_dev.sh` or `uv run uvicorn app.main:app --reload --host 0.0.0.0 --port ${PORT:-8000}` | Local dev. Port comes from **PORT** in `.env` (default 8000). One process, auto-reload. |
| **API (production)** | `./scripts/run_api.sh` | Deploy. Port from **PORT** in `.env`. Gunicorn + 4 Uvicorn workers. |
| **Background ingestion** | `./scripts/run_worker.sh` | Run in a **separate terminal** (or as a service). Needed only if you use **async** document ingest. Requires Redis. |

**Port:** Set **PORT** in `.env` (e.g. `PORT=8000`). **run_dev.sh** and **run_api.sh** use it so the API listens on that port. The Celery worker (**run_worker.sh**) does not use PORT—it is not a web server; it only connects to Redis.

**In short:**

- **Just developing / testing the API?** → Use `./scripts/run_dev.sh` (or uvicorn with `--port ${PORT:-8000}`). You don’t need the worker unless you’re testing async ingest.
- **Production?** → Run **run_api.sh** for the API and **run_worker.sh** for ingestion jobs.

### Environment

```bash
cd /var/www/html/chat_bot/ai_engine
uv sync
cp .env.example .env
```

Edit `.env` and set at least:

- **DATABASE_URL** — PostgreSQL with pgvector (use `__PASSWORD__` and **DATABASE_PASSWORD** if the password has special chars).
- **INTERNAL_JWT_SECRET** — Shared secret with Node for signing/verifying internal JWTs (ingest and file fetch). Never sent on the wire.
- **OPENAI_API_KEY** — For embeddings and chat.
- **REDIS_URL** — For Celery (ingestion workers). Default uses Redis DB 1 (e.g. `redis://localhost:6379/1`) so ai_engine does not use DB 0.
- **PORT** — API server port (default 8000). Used by `run_dev.sh` and `run_api.sh`.

### Run locally

```bash
# 1. API (dev) — use this for day-to-day development (port from .env PORT)
./scripts/run_dev.sh

# 2. Worker (only if you use async ingest) — second terminal
./scripts/run_worker.sh

# Optional: Celery beat (scheduled tasks)
./scripts/run_beat.sh
```

### Migrations

```bash
./scripts/migrate.sh
# or: uv run alembic upgrade head
```

### Production

- **API:** `./scripts/run_api.sh` (Gunicorn + Uvicorn workers).
- **Worker:** `./scripts/run_worker.sh`.

---

## 2. API surface (what you get out of the box)

| Endpoint | Purpose |
|----------|---------|
| `GET /health`, `GET /ready` | Liveness/readiness (root and under `/api/v1`). |
| `POST /api/v1/chat` | Chat with RAG + tools (needs auth). |
| `POST /api/v1/ingest` | Ingest documents (sync or enqueue). |
| `GET /api/v1/ingest/status` | Ingest job status. |
| `GET /api/v1/embed/config` | Embed widget config (e.g. for iframe). |
| `GET /api/v1/tools` | List tools for a bot. |
| `GET /api/v1/usage` | Usage (e.g. for billing). |

All protected routes need either:

- **Internal:** `X-Internal-Key`, `X-Tenant-Id`, `X-Bot-Id` (and optionally `X-Source-Id`), or  
- **Embed:** valid embed token (query or header).

---

## 3. Using each layer correctly

### Rule of thumb

- **API (`app/api/`)** — HTTP only: parse body/query, validate with schemas, call one service, return a response. No business logic, no direct DB/LLM.
- **Services (`app/services/`)** — All business logic. They use `db`, `llm`, and other services. They never import from `api`.
- **DB (`app/db/`)** — Session, models, repositories. All DB and vector access goes through repositories or the vector store.
- **LLM (`app/llm/`)** — Client, embeddings, chat, agent, tools, resilience. No HTTP or tenant awareness; tenants are passed in by services.
- **Core (`app/core/`)** — Auth, tenant context, request context, shared exceptions.

### Flow for one feature

1. **New HTTP endpoint** → add route in `app/api/v1/<feature>.py`, register in `app/api/v1/router.py`.
2. **Request/response shapes** → add or extend Pydantic models in `app/schemas/`.
3. **Business logic** → implement in `app/services/`; API calls the service.
4. **New data or queries** → add model in `app/db/models/`, repository in `app/db/repositories/`, use from services.
5. **New LLM tool** → implement in `app/llm/tools/`, register in `app/llm/tools/registry.py`.
6. **New ingest parser** → implement in `app/services/ingest/parsers/`, register in orchestrator.

---

## 4. Where to add or extend code

### New API endpoint

1. Create `app/api/v1/my_feature.py`:
   - Define `router = APIRouter()` and routes.
   - Use `Depends(require_internal_or_embed)` for protected routes to get `TenantContext`.
   - Use `Depends(pagination)` from `app.api.deps` if you need limit/offset.
2. In `app/api/v1/router.py`:  
   `api_router.include_router(my_feature.router, prefix="/my-feature", tags=["my-feature"])`.
3. Put request/response models in `app/schemas/` (e.g. `schemas/my_feature.py`).

### New business flow

1. Add a module under `app/services/`, e.g. `app/services/my_service.py`.
2. Use `get_session()` from `app.db.session`, repositories from `app.db.repositories`, and LLM from `app.llm` as needed.
3. Keep tenant scope: always take `tenant_id` and `bot_id` (from `TenantContext`) and pass them to DB/vector/tools.

### New LLM tool

1. Implement a class in `app/llm/tools/` that follows the same pattern as `SearchTool` / `CalculatorTool` (see `app/llm/tools/base.py`).
2. Register it in `app/llm/tools/registry.py` (e.g. `tool_registry.register(MyTool(...))` or per-bot).
3. The chat service already loads tools via `tool_registry.get_tools_for_bot` and injects the vector store for `SearchTool`; your tool will be available in the agent loop.

### New ingest parser (e.g. new file type)

1. Add a parser in `app/services/ingest/parsers/` extending the base parser.
2. Register it in the ingest orchestrator so it’s chosen by URL path or content type.
3. Orchestrator → chunker → `embed_upsert` → vector store; no need to touch API if the existing ingest endpoint is enough.

### New database table or query

1. Add a model in `app/db/models/`.
2. Create a repository in `app/db/repositories/` that uses that model.
3. Run migrations: `alembic revision --autogenerate -m "add_my_table"`, then `alembic upgrade head`.
4. Use the repository only from services (or from the vector store if it’s vector-related).

### New auth or tenant behavior

- **Internal key / embed token** — `app/core/security/auth.py`, `app/core/security/embed_token.py`.
- **Tenant context** — `app/core/tenant.py`.
- **Request context (e.g. request_id, user_id)** — `app/core/context.py`; use `Depends(get_request_context)` in routes that need it.

### Observability

- **Logging** — `app/observability/logging.py`; use structured logging in services.
- **Metrics** — `app/observability/metrics.py` (placeholder); extend for Prometheus/statsd.
- **Request logging** — `app/observability/middleware.py` (RequestLoggingMiddleware); extend if you need more request-level data.
- **Tracing** — `app/observability/tracing.py` (placeholder); add OpenTelemetry or similar here.

---

## 5. Multi-tenancy and auth

- Every protected request is tied to a **tenant** and **bot** via `TenantContext` (from `require_internal_or_embed` or `require_internal_jwt`).
- **Always** pass `tenant_id` and `bot_id` into services; services pass them to repositories and the vector store so all data is scoped.
- Never use raw “global” queries that ignore tenant/bot; use the existing repository and vector store APIs that take `tenant_id` and `bot_id`.

---

## 6. Testing

- Tests live under `tests/`; pytest is configured in `pyproject.toml` (asyncio mode, testpaths).
- Run: `uv run pytest`.
- Integration tests (e.g. `tests/integration/api/test_health.py`) hit the API; use fixtures for DB and auth so tests stay isolated.

---

## 7. Configuration and constants

- **Env and settings** — `app/config/settings.py`; add new env vars there and in `.env.example`.
- **Constants** — `app/config/constants.py`; use for limits, model names, etc., so they’re not scattered.

---

## 8. Summary: folder → use it by…

| Folder / file | Use it to the full extent by… |
|---------------|-------------------------------|
| **app/main.py** | Mount new routers, add middleware, keep lifespan in `lifespan.py`. |
| **app/lifespan.py** | Add startup/shutdown steps (e.g. warm caches, extra health checks). |
| **app/api/** | Add v1 (or v2) routes; keep HTTP and validation only; depend on `deps` for auth and pagination. |
| **app/schemas/** | Define all request/response and shared DTOs; keep API validation in one place. |
| **app/core/** | Centralize auth, tenant/request context, rate limits, and shared exceptions. |
| **app/services/** | Implement all business flows; call db + llm; never import from api. |
| **app/db/** | Add models and repositories for new data; keep all SQL/vector access here. |
| **app/llm/** | Add tools, adjust agent flow, add resilience (retry/fallback); keep LLM unaware of HTTP/tenant. |
| **app/config/** | Add settings and constants; reference from the rest of the app. |
| **app/observability/** | Add metrics, tracing, and richer logging without putting logic in routes. |
| **app/workers/** | Add Celery tasks for heavy or async work; reuse the same services and DB. |
| **scripts/** | Add one-off or production run scripts (e.g. new workers, cron jobs). |
| **migrations/** | Keep schema changes in Alembic; run after model/repo changes. |
| **docs/** | Keep architecture (ARCHITECTURE.md) and this usage guide up to date when you add layers or conventions. |

Using the structure this way keeps the codebase consistent, testable, and ready to scale (more tenants, more bots, more tools, and more ingest types) without mixing HTTP, business logic, and data access.
