# AI Engine

Multi-tenant RAG AI engine for the SaaS chatbot platform. FastAPI + pgvector + Celery.

## Setup

```bash
uv sync
cp .env.example .env
# Edit .env with DATABASE_URL, INTERNAL_JWT_SECRET, OPENAI_API_KEY, REDIS_URL
```

## Run

```bash
# Dev API (port from .env PORT, default 8000)
./scripts/run_dev.sh

# Production API
./scripts/run_api.sh

# Celery worker (ingestion)
./scripts/run_worker.sh
```

### Metrics and tracing when using `run_dev.sh`

- **Metrics:** With the API running, open **http://localhost:8000/metrics** (or `http://<host>:${PORT}/metrics`). Disable with `METRICS_ENABLED=false` in `.env`.
- **Tracing (Jaeger):** Jaeger does not run inside the app. Start it separately, then point the app at it.

**1. Start Jaeger (one terminal):**

```bash
docker run -d --name jaeger \
  -p 16686:16686 \
  -p 4318:4318 \
  -e COLLECTOR_OTLP_ENABLED=true \
  jaegertracing/all-in-one:latest
```

**2. In `.env`:**

```bash
TRACING_ENABLED=true
OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318
```

**3. Start the API:** `./scripts/run_dev.sh`

**4. Open Jaeger UI:** **http://localhost:16686** → Service: `ai_engine` → Find Traces.

To stop Jaeger: `docker stop jaeger && docker rm jaeger`.

## Documentation

- **AI Engine docs:** [docs/](docs/README.md) — setup, configuration, API reference, architecture overview, development.
- **Full production architecture:** [../docs/AI_ENGINE_PRODUCTION_ARCHITECTURE.md](../docs/AI_ENGINE_PRODUCTION_ARCHITECTURE.md).
