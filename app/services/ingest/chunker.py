"""Semantic chunking: split on paragraph/sentence boundaries with overlap and section metadata."""

import re
from dataclasses import dataclass

from app.config import settings


@dataclass
class ChunkWithMeta:
    """A chunk of text with metadata for retrieval and citation."""

    content: str
    chunk_index: int
    section: str | None
    char_start: int
    char_end: int
    parent_content: str | None = None


# Section header: "1. Title", "2. Dial Call", or short title line
SECTION_HEADER_RE = re.compile(r"^(\d+[.)]\s*.{1,120})$", re.MULTILINE)
SHORT_HEADING_RE = re.compile(r"^([A-Z][^.\n]{5,80})$", re.MULTILINE)


def _normalize(text: str) -> str:
    """Collapse excessive whitespace, keep paragraph breaks."""
    if not text:
        return ""
    s = re.sub(r"\n{3,}", "\n\n", text)
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r" *\n *", "\n", s)
    return s.strip()


def _detect_section(line: str) -> str | None:
    """If line looks like a section header, return it trimmed; else None."""
    line = line.strip()
    if not line or len(line) > 120:
        return None
    # Numbered section: "1. Get Token", "2) Dial Call"
    if SECTION_HEADER_RE.match(line):
        return line
    # Exclude code/JSON and key-value lines (e.g. "Method: POST", "Headers: ...")
    if "{" in line or "}" in line or ": " in line:
        return None
    if SHORT_HEADING_RE.match(line) and not line.endswith("."):
        return line
    return None


def _split_paragraphs(text: str) -> list[str]:
    """Split by double newline first, then single newline."""
    parts = re.split(r"\n\n+", text)
    out: list[str] = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if "\n" in p:
            out.extend(seg.strip() for seg in p.split("\n") if seg.strip())
        else:
            out.append(p)
    return out


def _split_long(segment: str, max_len: int) -> list[str]:
    """Split a long segment by sentence then space."""
    if len(segment) <= max_len:
        return [segment] if segment.strip() else []
    # Try ". " then " "
    for sep in [". ", " "]:
        if sep in segment:
            parts = [x.strip() for x in segment.split(sep) if x.strip()]
            if len(parts) > 1:
                result: list[str] = []
                current = ""
                for i, part in enumerate(parts):
                    add = part + (sep if i < len(parts) - 1 else "")
                    if len(current) + len(add) <= max_len:
                        current += add
                    else:
                        if current:
                            result.append(current.strip())
                        current = add
                if current:
                    result.append(current.strip())
                return result
    # Fallback: fixed-size split
    return [segment[i : i + max_len] for i in range(0, len(segment), max_len)]


_BOILERPLATE_PATTERNS = re.compile(
    r"(?i)"
    r"(facebook|twitter|instagram|linkedin|youtube|pinterest|tiktok)"
    r".*(facebook|twitter|instagram|linkedin|youtube|pinterest|tiktok)"
    r"|^(copyright|©|all rights reserved|privacy policy|terms of use|cookie policy)"
    r"|^(home|about\s*us|contact\s*us|pricing|blog|faq|sitemap)\s+(home|about|contact|pricing|blog|faq|sitemap)"
    r"|(subscribe|newsletter|sign\s*up\s*for).{0,30}(email|updates|newsletter)"
)


def _is_boilerplate(text: str) -> bool:
    """Detect navigation menus, footers, social media links, and other non-informational content."""
    stripped = text.strip()
    if len(stripped) < settings.boilerplate_min_chunk_len:
        return True

    words = stripped.split()
    if not words:
        return True

    link_like = sum(1 for w in words if w.startswith(("http", "www.", "@")) or len(w) <= 2)
    if link_like / len(words) > 0.4:
        return True

    if _BOILERPLATE_PATTERNS.search(stripped):
        unique_words = set(w.lower() for w in words if len(w) > 2)
        if len(unique_words) < 10:
            return True

    return False


def chunk_text(
    text: str,
    chunk_size: int | None = None,
    overlap: int | None = None,
    max_chunk_size: int | None = None,
) -> list[ChunkWithMeta]:
    """
    Semantic chunking: paragraph -> line -> sentence -> word.
    Returns chunks with content, chunk_index, section, and char range for citation.
    """
    target = chunk_size if chunk_size is not None else settings.chunk_target_size
    overlap_val = overlap if overlap is not None else settings.chunk_overlap
    max_size = max_chunk_size if max_chunk_size is not None else settings.chunk_max_size

    normalized = _normalize(text)
    if not normalized:
        return []

    # Build segments (text, section)
    segments: list[tuple[str, str | None]] = []
    current_section: str | None = None
    for para in _split_paragraphs(normalized):
        first_line = para.split("\n")[0] if "\n" in para else para
        detected = _detect_section(first_line)
        if detected:
            current_section = detected
        if len(para) <= max_size:
            segments.append((para, current_section))
        else:
            for sub in _split_long(para, max_size):
                segments.append((sub, current_section))

    # Merge segments into chunks of ~target size with overlap
    chunks_out: list[tuple[str, str | None]] = []
    current: list[tuple[str, str | None]] = []
    current_len = 0
    for seg, section in segments:
        seg_len = len(seg) + (1 if current else 0)
        if current and current_len + seg_len > max_size:
            chunk_str = " ".join(s for s, _ in current).strip()
            last_section = current[-1][1] if current else section
            if chunk_str:
                chunks_out.append((chunk_str, last_section))
            overlap_str = chunk_str[-overlap_val:] if len(chunk_str) >= overlap_val else ""
            current = [(overlap_str, last_section)] if overlap_str else []
            current_len = len(overlap_str)
        current.append((seg, section))
        current_len += seg_len
    if current:
        chunk_str = " ".join(s for s, _ in current).strip()
        if chunk_str:
            chunks_out.append((chunk_str, current[-1][1]))

    # Resolve char_start/char_end and filter boilerplate
    result: list[ChunkWithMeta] = []
    search_from = 0
    final_index = 0
    for content, section in chunks_out:
        if _is_boilerplate(content):
            continue

        content_flat = content.replace("\n", " ")
        idx = normalized.find(content_flat[: min(80, len(content_flat))], search_from)
        if idx < 0:
            idx = search_from
        end = min(idx + len(content), len(normalized))
        result.append(
            ChunkWithMeta(
                content=content,
                chunk_index=final_index,
                section=section,
                char_start=idx,
                char_end=end,
            )
        )
        search_from = end
        final_index += 1

    # Parent-child: attach surrounding context from adjacent chunks
    for i, chunk in enumerate(result):
        parts = []
        if i > 0:
            parts.append(result[i - 1].content[-200:])
        parts.append(chunk.content)
        if i < len(result) - 1:
            parts.append(result[i + 1].content[:200])
        chunk.parent_content = "\n\n".join(parts)

    return result


def chunk_text_simple(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """Legacy: fixed-size chunking. Prefer chunk_text() for production."""
    chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap, max_chunk_size=chunk_size + 200)
    return [c.content for c in chunks]
