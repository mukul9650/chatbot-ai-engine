"""CSV parser (stdlib csv). Produces readable text from rows for embedding."""

import csv
from io import BytesIO, StringIO

from app.services.ingest.parsers.base import BaseParser


class CSVParser(BaseParser):
    async def parse(self, source: str, content: bytes | str | None = None) -> str:
        if content is None:
            return ""
        if isinstance(content, str):
            raw = content.encode("utf-8", errors="replace")
        else:
            raw = content
        try:
            text = raw.decode("utf-8", errors="replace")
            reader = csv.reader(StringIO(text))
            rows = list(reader)
            if not rows:
                return ""
            # Header row
            lines = [" | ".join(cell.strip() for cell in rows[0])]
            for row in rows[1:]:
                lines.append(" | ".join(cell.strip() for cell in row))
            return "\n".join(lines)
        except Exception:
            return ""
