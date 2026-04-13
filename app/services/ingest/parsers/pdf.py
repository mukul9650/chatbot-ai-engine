"""PDF parser (pypdf)."""

from io import BytesIO

from pypdf import PdfReader

from app.services.ingest.parsers.base import BaseParser


class PDFParser(BaseParser):
    async def parse(self, source: str, content: bytes | str | None = None) -> str:
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        try:
            reader = PdfReader(BytesIO(content))
            parts = []
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    parts.append(text)
            return "\n\n".join(parts) or ""
        except Exception:
            return ""
