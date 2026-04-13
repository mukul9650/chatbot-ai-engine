"""Excel parser (openpyxl). Supports .xlsx; extracts all sheets as text."""

from io import BytesIO

from openpyxl import load_workbook

from app.services.ingest.parsers.base import BaseParser


class ExcelParser(BaseParser):
    async def parse(self, source: str, content: bytes | str | None = None) -> str:
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        try:
            wb = load_workbook(BytesIO(content), read_only=True, data_only=True)
            parts = []
            for sheet in wb.worksheets:
                sheet_lines = [f"Sheet: {sheet.title}"]
                for row in sheet.iter_rows(values_only=True):
                    row_str = " | ".join(str(c) if c is not None else "" for c in row)
                    if row_str.strip():
                        sheet_lines.append(row_str)
                if len(sheet_lines) > 1:
                    parts.append("\n".join(sheet_lines))
            wb.close()
            return "\n\n".join(parts) or ""
        except Exception:
            return ""
