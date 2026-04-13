"""Resolve bot config for widget."""

from dataclasses import dataclass


@dataclass
class EmbedConfigResult:
    bot_name: str
    theme: str | None
    placeholder: str | None


async def get_config(token: str | None) -> EmbedConfigResult:
    # TODO: validate token, load bot name/theme from BFF or local cache
    return EmbedConfigResult(bot_name="Assistant", theme=None, placeholder="Ask something...")


embed_config_service = type("EmbedConfigService", (), {"get_config": get_config})()
