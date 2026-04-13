"""Alembic env (async via asyncpg)."""

import asyncio
from logging.config import fileConfig
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

from alembic import context
from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import create_async_engine

from app.config import settings
from app.db.base import Base
from app.db.models import DocChunk, Conversation, Message, IngestionJob, UsageEvent  # noqa: F401

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name)
target_metadata = Base.metadata
# Ensure async URL (asyncpg) for migrations; .env may have postgresql://
# Strip schema= from query string (asyncpg.connect doesn't accept it)
migration_url = settings.database_url
if "asyncpg" not in migration_url and migration_url.startswith("postgresql"):
    migration_url = migration_url.replace("postgresql://", "postgresql+asyncpg://", 1)
parsed = urlparse(migration_url)
if parsed.query:
    qs = parse_qs(parsed.query, keep_blank_values=True)
    qs.pop("schema", None)
    new_query = urlencode([(k, v[0] if isinstance(v, list) else v) for k, v in qs.items()])
    migration_url = urlunparse(parsed._replace(query=new_query))
# Don't set_main_option: URL may contain % (e.g. %40) which breaks ConfigParser interpolation


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode (no DB connection)."""
    context.configure(url=migration_url, target_metadata=target_metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection: Connection) -> None:
    context.configure(connection=connection, target_metadata=target_metadata)
    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    """Connect with asyncpg and run migrations inside a sync runner."""
    connectable = create_async_engine(migration_url, poolclass=pool.NullPool)
    async with connectable.connect() as connection:
        await connection.run_sync(do_run_migrations)
    await connectable.dispose()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode (async engine)."""
    asyncio.run(run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
