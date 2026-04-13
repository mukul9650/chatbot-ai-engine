#!/usr/bin/env bash
# Production API: Gunicorn + Uvicorn worker. Port from PORT in .env (default 8000).
set -e
cd "$(dirname "$0")/.."
[ -f .env ] && set -a && . .env && set +a
exec uv run gunicorn app.main:app \
  -k uvicorn.workers.UvicornWorker \
  -w 4 \
  -b "0.0.0.0:${PORT:-8000}" \
  --max-requests 1000 \
  --max-requests-jitter 50
