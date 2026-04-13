#!/usr/bin/env bash
# Celery beat (optional scheduled ingest)
set -e
cd "$(dirname "$0")/.."
exec uv run celery -A app.workers.celery_app beat -l info
