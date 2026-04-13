#!/usr/bin/env bash
# Celery worker for ingestion
set -e
cd "$(dirname "$0")/.."
exec uv run celery -A app.workers.celery_app worker -Q default,heavy -c 2 -l info
