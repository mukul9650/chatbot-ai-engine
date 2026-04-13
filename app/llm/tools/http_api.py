"""HttpApiCallerTool — execute configured HTTP API calls from the agent loop.

Each instance represents one enabled API endpoint for a specific agent.
The LLM calls it when it decides an action is needed; the tool resolves
parameters from form_context (pre-filled) or LLM-supplied arguments,
substitutes them into the request template, executes, and returns a
structured result for the LLM to synthesise into its reply.

Design principles:
  • Never expose URLs, auth credentials, or internal config to the LLM.
  • Only declare parameters the LLM actually needs to supply (pre-filled
    form fields are resolved automatically).
  • Validate all required parameters before executing; return a clear
    "need more info" string if any are missing so the LLM can ask.
  • Cap response size to keep token usage predictable.
  • Always return a plain-English string the LLM can reason about.
"""

import json
import re
import time
from base64 import b64encode
from typing import Any

import httpx

from app.llm.tools.base import BaseTool
from app.observability.logging import get_logger

logger = get_logger(__name__)

_DEFAULT_TIMEOUT_SEC = 30.0
_MAX_RESPONSE_CHARS = 3_000


# ── Name / label helpers ────────────────────────────────────────────

def _to_tool_name(display_name: str, config_id: str) -> str:
    """Stable, valid LLM function name derived from display name + id suffix."""
    slug = re.sub(r"[^a-z0-9]+", "_", display_name.lower().strip()).strip("_")
    slug = slug[:40] or "action"
    # Append a short ID suffix to guarantee uniqueness across tools.
    suffix = config_id.replace("-", "")[:6]
    return f"act_{slug}_{suffix}"


def _humanize(field_name: str) -> str:
    """Turn snake_case into a natural language label for LLM parameter docs."""
    name = field_name.replace("_id", " ID").replace("_no", " number")
    return " ".join(w.capitalize() for w in re.split(r"[_\s]+", name) if w)


# ── Body template substitution ───────────────────────────────────────

def _substitute_template(template: str, params: dict[str, Any]) -> str:
    """Substitute named params into a body template string.

    Handles two common template styles:
      1. ``{"key": "{{mobile_no}}"}``  — Mustache-style placeholder
      2. ``{"key": mobile_no}``        — Bare identifier (invalid JSON value)

    Returns valid JSON; falls back to building JSON from key/value pairs
    extracted via regex if direct substitution still yields invalid JSON.
    """
    if not template or not template.strip():
        return "{}"

    result = template
    for key, value in params.items():
        str_val = str(value) if value is not None else ""
        # Mustache-style: {{field_name}}
        result = result.replace(f"{{{{{key}}}}}", str_val)
        # Bare-identifier style: "some_key": field_name  →  "some_key": "str_val"
        # Use a capturing group instead of variable-length lookbehind (unsupported in re)
        result = re.sub(
            rf'("[^"]+"\s*:\s*){re.escape(key)}(\s*[,}}\n\r])',
            lambda m, v=str_val: f'{m.group(1)}"{v}"{m.group(2)}',
            result,
        )

    try:
        return json.dumps(json.loads(result))
    except json.JSONDecodeError:
        # Heuristic fallback: extract "key": value pairs
        pairs = re.findall(r'"([^"]+)"\s*:\s*(?:"([^"]*)"|([\w.\-]+))', result)
        if pairs:
            obj = {k: (vq if vq else vb) for k, vq, vb in pairs}
            return json.dumps(obj)
        return "{}"


# ── Tool class ────────────────────────────────────────────────────────

class HttpApiCallerTool(BaseTool):
    """Execute a tenant-configured HTTP API call.

    Parameters exposed to the LLM are only those NOT already provided by
    ``form_context``; pre-filled fields are resolved transparently.
    """

    # ── Constructor ────────────────────────────────────────────────

    def __init__(
        self,
        tool_config_id: str,
        display_name: str,
        description: str | None,
        url: str,
        method: str,
        headers: dict[str, str] | None,
        query_params: dict[str, str] | None,
        body_template: str | None,
        auth_type: str,
        auth_basic_user: str | None,
        auth_basic_password: str | None,
        auth_bearer_token: str | None,
        timeout_seconds: int,
        field_mappings: dict[str, str],   # slot → form_field_name
        form_context: dict[str, Any] | None,
    ) -> None:
        self._id = tool_config_id
        self._display_name = display_name
        self._url = url
        self._method = method.upper()
        self._static_headers: dict[str, str] = dict(headers or {})
        self._static_query: dict[str, str] = dict(query_params or {})
        self._body_template = body_template or ""
        self._auth_type = (auth_type or "NONE").upper()
        self._auth_basic_user = auth_basic_user
        self._auth_basic_password = auth_basic_password
        self._auth_bearer_token = auth_bearer_token
        self._timeout = float(timeout_seconds or _DEFAULT_TIMEOUT_SEC)
        self._field_mappings: dict[str, str] = dict(field_mappings or {})
        self._form_context: dict[str, Any] = dict(form_context or {})

        # LLM-visible attributes
        self.name = _to_tool_name(display_name, tool_config_id)
        self.description = self._make_description(description)
        self.parameters = self._make_parameters()

    # ── Schema helpers ─────────────────────────────────────────────

    def _make_description(self, description: str | None) -> str:
        if description and description.strip():
            return description.strip()
        return f"Perform the '{self._display_name}' action to retrieve information or complete a request for the user."

    def _make_parameters(self) -> dict[str, Any]:
        """Return only the fields the LLM must supply (not already in form_context)."""
        needed: set[str] = set(self._field_mappings.values())
        params: dict[str, Any] = {}
        for field in sorted(needed):
            val = self._form_context.get(field)
            if val is not None and val != "" and val != []:
                continue  # pre-filled — LLM doesn't need to ask
            params[field] = {
                "type": "string",
                "description": _humanize(field),
            }
        return params

    # ── Request builders ───────────────────────────────────────────

    def _resolve_params(self, llm_kwargs: dict[str, Any]) -> dict[str, Any]:
        """Merge form_context + LLM-supplied kwargs into a single param dict."""
        resolved: dict[str, Any] = {}
        for field in set(self._field_mappings.values()):
            form_val = self._form_context.get(field)
            if form_val is not None and form_val != "":
                resolved[field] = form_val
            elif field in llm_kwargs:
                resolved[field] = llm_kwargs[field]
        return resolved

    def _auth_headers(self) -> dict[str, str]:
        if self._auth_type == "BEARER" and self._auth_bearer_token:
            return {"Authorization": f"Bearer {self._auth_bearer_token}"}
        if self._auth_type == "BASIC" and self._auth_basic_user:
            creds = f"{self._auth_basic_user}:{self._auth_basic_password or ''}"
            return {"Authorization": f"Basic {b64encode(creds.encode()).decode()}"}
        return {}

    def _build_headers(self, resolved: dict[str, Any]) -> dict[str, str]:
        hdrs = {"Content-Type": "application/json"}
        for key, val in self._static_headers.items():
            slot = f"header.{key}"
            field = self._field_mappings.get(slot)
            hdrs[key] = str(resolved[field]) if field and field in resolved else val
        hdrs.update(self._auth_headers())
        return hdrs

    def _build_query(self, resolved: dict[str, Any]) -> dict[str, str]:
        qp: dict[str, str] = {}
        for key, val in self._static_query.items():
            slot = f"query.{key}"
            field = self._field_mappings.get(slot)
            qp[key] = str(resolved[field]) if field and field in resolved else val
        for slot, field in self._field_mappings.items():
            if slot.startswith("query.") and field in resolved:
                qp.setdefault(slot[len("query."):], str(resolved[field]))
        return qp

    def _build_body(self, resolved: dict[str, Any]) -> str | None:
        if self._method not in ("POST", "PUT", "PATCH"):
            return None

        body_params: dict[str, Any] = {}
        for slot, field in self._field_mappings.items():
            if slot.startswith("body.") and field in resolved:
                body_params[slot[len("body."):]] = resolved[field]

        if self._body_template.strip():
            return _substitute_template(self._body_template, body_params)

        return json.dumps(body_params) if body_params else "{}"

    # ── Response formatter ─────────────────────────────────────────

    def _format_response(self, status: int, text: str) -> str:
        if status >= 500:
            return "The service is temporarily unavailable. Please try again later."
        if status == 401 or status == 403:
            return "Authentication failed for this action. Please contact support."
        if status == 404:
            return "The requested information was not found."
        if status >= 400:
            return f"The action could not be completed (error {status}). Please verify the information and try again."

        try:
            data = json.loads(text)
            # Present as explicit field list so the LLM can see exactly what
            # is and is not available — prevents fabricating absent fields.
            if isinstance(data, dict):
                field_lines = "\n".join(
                    f"  {k}: {json.dumps(v, ensure_ascii=False)}"
                    for k, v in data.items()
                )
                return (
                    f"Action returned the following fields (ONLY these fields exist — "
                    f"do NOT infer or fabricate any field not listed here):\n{field_lines}"
                )[:_MAX_RESPONSE_CHARS]
            # Lists or other types — fall back to compact JSON
            return json.dumps(data, ensure_ascii=False)[:_MAX_RESPONSE_CHARS]
        except json.JSONDecodeError:
            return text[:_MAX_RESPONSE_CHARS]

    # ── Main execution ─────────────────────────────────────────────

    async def run(self, **kwargs: Any) -> str:
        """Execute the HTTP call and return a result string for the LLM.

        Called by the agent loop after the LLM decides to invoke this tool.
        Missing required params return a "need more info" string so the LLM
        can ask the user rather than failing silently.
        """
        resolved = self._resolve_params(kwargs)

        # Validate all LLM-required params are present
        missing = set(self.parameters.keys()) - set(resolved.keys())
        if missing:
            missing_labels = ", ".join(_humanize(f) for f in sorted(missing))
            return (
                f"Cannot complete this action — the following information "
                f"is still needed: {missing_labels}."
            )

        headers = self._build_headers(resolved)
        query = self._build_query(resolved)
        body = self._build_body(resolved)

        logger.info(
            "http_api_tool_invoked",
            tool_name=self.name,
            display_name=self._display_name,
            method=self._method,
            url=self._url,
            resolved_params={k: ("***" if "password" in k.lower() or "secret" in k.lower() else v)
                             for k, v in resolved.items()},
            llm_supplied_params=list(kwargs.keys()),
        )
        start = time.monotonic()

        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                if self._method == "GET":
                    resp = await client.get(self._url, headers=headers, params=query)
                elif self._method == "POST":
                    resp = await client.post(
                        self._url, headers=headers, params=query, content=body
                    )
                elif self._method == "PUT":
                    resp = await client.put(
                        self._url, headers=headers, params=query, content=body
                    )
                elif self._method == "PATCH":
                    resp = await client.patch(
                        self._url, headers=headers, params=query, content=body
                    )
                elif self._method == "DELETE":
                    resp = await client.delete(self._url, headers=headers, params=query)
                else:
                    return "Unsupported method configuration."

            elapsed_ms = round((time.monotonic() - start) * 1000, 1)
            formatted = self._format_response(resp.status_code, resp.text)
            logger.info(
                "http_api_tool_completed",
                tool_name=self.name,
                display_name=self._display_name,
                status=resp.status_code,
                elapsed_ms=elapsed_ms,
                response_preview=formatted[:200],
            )
            return formatted

        except httpx.TimeoutException:
            logger.warning("http_api_tool_timeout", tool=self.name, timeout=self._timeout)
            return "The action timed out. Please try again in a moment."

        except httpx.RequestError as exc:
            logger.warning("http_api_tool_request_error", tool=self.name, error=str(exc)[:200])
            return "Unable to complete the action due to a connectivity issue. Please try again."

        except Exception as exc:
            logger.error("http_api_tool_unexpected", tool=self.name, error=str(exc)[:200])
            return "An unexpected error occurred. Please try again later."
