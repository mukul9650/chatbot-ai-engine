"""JSON parser. Flattens to readable text (keys and values) for embedding."""

import json

from app.services.ingest.parsers.base import BaseParser


def _json_to_lines(obj: object, prefix: str = "") -> list[str]:
    """Recursively turn JSON into one line per scalar or short structure."""
    lines: list[str] = []
    if obj is None:
        return [f"{prefix}: null"]
    if isinstance(obj, bool):
        return [f"{prefix}: {str(obj).lower()}"]
    if isinstance(obj, (int, float)):
        return [f"{prefix}: {obj}"]
    if isinstance(obj, str):
        s = obj.replace("\n", " ").strip()
        if len(s) > 500:
            s = s[:500] + "..."
        return [f"{prefix}: {s}"] if prefix else [s]
    if isinstance(obj, list):
        for i, item in enumerate(obj):
            if isinstance(item, (dict, list)):
                lines.extend(_json_to_lines(item, f"{prefix}[{i}]" if prefix else f"[{i}]"))
            else:
                lines.extend(_json_to_lines(item, f"{prefix}[{i}]" if prefix else f"[{i}]"))
        return lines
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else k
            if isinstance(v, (dict, list)):
                lines.extend(_json_to_lines(v, key))
            else:
                lines.extend(_json_to_lines(v, key))
        return lines
    return lines


class JSONParser(BaseParser):
    async def parse(self, source: str, content: bytes | str | None = None) -> str:
        if content is None:
            return ""
        if isinstance(content, str):
            raw = content.encode("utf-8", errors="replace")
        else:
            raw = content
        try:
            text = raw.decode("utf-8", errors="replace")
            obj = json.loads(text)
            lines = _json_to_lines(obj)
            return "\n".join(lines) if lines else ""
        except Exception:
            return ""
