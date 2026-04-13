"""DOCX parser (python-docx)."""

from io import BytesIO

from docx import Document

from app.services.ingest.parsers.base import BaseParser


class DOCXParser(BaseParser):
    async def parse(self, source: str, content: bytes | str | None = None) -> str:
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        try:
            doc = Document(BytesIO(content))
            parts = []
            for para in doc.paragraphs:
                if para.text.strip():
                    parts.append(para.text)
            for table in doc.tables:
                for row in table.rows:
                    row_text = " ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                    if row_text:
                        parts.append(row_text)
            return "\n\n".join(parts) or ""
        except Exception:
            return ""
