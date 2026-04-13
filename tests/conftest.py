"""Pytest fixtures (client, db, tenant)."""

import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app


@pytest.fixture
def tenant_context():
    return {"tenant_id": "00000000-0000-0000-0000-000000000001", "bot_id": "00000000-0000-0000-0000-000000000002"}


@pytest.fixture
async def client():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac
