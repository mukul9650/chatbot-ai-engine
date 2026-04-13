"""Anthropic (Claude) async client wrapper."""

from anthropic import AsyncAnthropic

from app.config import settings

_client: AsyncAnthropic | None = None


def get_anthropic_client() -> AsyncAnthropic:
    global _client
    if _client is None:
        _client = AsyncAnthropic(
            api_key=settings.anthropic_api_key,
            timeout=settings.anthropic_timeout_sec,
        )
    return _client
