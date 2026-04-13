"""EmbedConfigResponse."""

from pydantic import BaseModel


class EmbedConfigResponse(BaseModel):
    bot_name: str
    theme: str | None = None
    placeholder: str | None = None
