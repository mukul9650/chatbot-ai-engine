"""Markdown parser. Strips markdown to plain text for embedding (README, docs)."""

import re

from app.services.ingest.parsers.base import BaseParser


def _markdown_to_plain(text: str) -> str:
    """Convert markdown to plain text: keep structure, remove syntax."""
    if not text:
        return ""
    s = text
    # Code blocks: remove fence, keep content
    s = re.sub(r"```[\w]*\n(.*?)```", r"\1", s, flags=re.DOTALL)
    # Inline code
    s = re.sub(r"`([^`]+)`", r"\1", s)
    # Headers: keep text, drop # and setext underlines
    s = re.sub(r"^#{1,6}\s*(.+)$", r"\1", s, flags=re.MULTILINE)
    s = re.sub(r"^(.+)\n[=-]+\s*$", r"\1", s, flags=re.MULTILINE)
    # Links: [text](url) -> text
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
    # Images: ![alt](url) -> alt
    s = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", s)
    # Bold/italic
    s = re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
    s = re.sub(r"\*([^*]+)\*", r"\1", s)
    s = re.sub(r"__([^_]+)__", r"\1", s)
    s = re.sub(r"_([^_]+)_", r"\1", s)
    # List markers
    s = re.sub(r"^\s*[-*+]\s+", " ", s, flags=re.MULTILINE)
    s = re.sub(r"^\s*\d+\.\s+", " ", s, flags=re.MULTILINE)
    # Blockquote
    s = re.sub(r"^>\s*", "", s, flags=re.MULTILINE)
    # Collapse excess newlines
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


class MarkdownParser(BaseParser):
    async def parse(self, source: str, content: bytes | str | None = None) -> str:
        if content is None:
            return ""
        if isinstance(content, bytes):
            content = content.decode("utf-8", errors="replace")
        return _markdown_to_plain(content)
