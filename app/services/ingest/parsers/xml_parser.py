"""XML parser (stdlib + bs4 fallback). Extracts text from elements."""

import xml.etree.ElementTree as ET

from app.services.ingest.parsers.base import BaseParser


def _elem_text(elem: ET.Element) -> str:
    """Recursive text and tail from element."""
    parts = [elem.text or ""]
    for child in elem:
        parts.append(_elem_text(child))
        parts.append(child.tail or "")
    return "".join(parts).strip()


class XMLParser(BaseParser):
    async def parse(self, source: str, content: bytes | str | None = None) -> str:
        if content is None:
            return ""
        if isinstance(content, str):
            raw = content.encode("utf-8", errors="replace")
        else:
            raw = content
        try:
            text = raw.decode("utf-8", errors="replace")
            root = ET.fromstring(text)
            return _elem_text(root).replace("\n\n\n", "\n\n").strip()
        except ET.ParseError:
            try:
                from bs4 import BeautifulSoup
                soup = BeautifulSoup(raw, "html.parser")
                return soup.get_text(separator="\n").strip()
            except Exception:
                return ""
        except Exception:
            return ""
