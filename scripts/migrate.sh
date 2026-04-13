#!/usr/bin/env bash
# Alembic upgrade head
set -e
cd "$(dirname "$0")/.."
exec uv run alembic -c alembic.ini upgrade head
