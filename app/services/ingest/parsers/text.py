"""Plain text, markdown."""

from app.services.ingest.parsers.base import BaseParser


class TextParser(BaseParser):
    async def parse(self, source: str, content: bytes | str | None = None) -> str:
        if content is None:
            return ""
        return content.decode("utf-8") if isinstance(content, bytes) else content
