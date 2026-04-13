#!/usr/bin/env bash
# Development API: Uvicorn with reload. Port from PORT in .env (default 8000).
set -e
cd "$(dirname "$0")/.."
[ -f .env ] && set -a && . .env && set +a
exec uv run uvicorn app.main:app --reload --host 0.0.0.0 --port "${PORT:-8000}"
