"""Async engine, session factory, lifespan."""

from contextlib import asynccontextmanager
from typing import AsyncGenerator
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.config import settings
from app.db.base import Base

# Use asyncpg; .env may have postgresql:// (sync driver would require psycopg2)
# Strip schema= from query (asyncpg.connect doesn't accept it)
_database_url = settings.database_url
if _database_url.startswith("postgresql://") and "+asyncpg" not in _database_url:
    _database_url = _database_url.replace("postgresql://", "postgresql+asyncpg://", 1)
parsed = urlparse(_database_url)
if parsed.query:
    qs = parse_qs(parsed.query, keep_blank_values=True)
    qs.pop("schema", None)
    new_query = urlencode([(k, v[0] if isinstance(v, list) else v) for k, v in qs.items()])
    _database_url = urlunparse(parsed._replace(query=new_query))

engine = create_async_engine(
    _database_url,
    echo=False,
    pool_pre_ping=True,
    pool_size=settings.db_pool_size,
    max_overflow=settings.db_max_overflow,
    pool_timeout=settings.db_pool_timeout_sec,
    connect_args={"command_timeout": 30},
)

async_session_factory = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autocommit=False,
    autoflush=False,
)


@asynccontextmanager
async def get_session() -> AsyncGenerator[AsyncSession, None]:
    async with async_session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


async def init_db() -> None:
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def close_db() -> None:
    await engine.dispose()
