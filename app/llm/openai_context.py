"""OpenAI chat context limits: clamp completion budget and trim prompts when over window.

Avoids 400 errors when messages + functions + max_tokens exceed the model window.

Values sourced from: https://platform.openai.com/docs/models
"""

from __future__ import annotations

import json
from typing import Any

from app.observability.logging import get_logger

logger = get_logger(__name__)

# Context window (prompt + completion) and max output tokens per model.
# Source: https://platform.openai.com/docs/models/<model-name>
_OPENAI_CONTEXT_LIMIT: dict[str, int] = {
    "gpt-4.1":       1_047_576,   # https://platform.openai.com/docs/models/gpt-4.1
    "gpt-4.1-mini":  1_047_576,   # https://platform.openai.com/docs/models/gpt-4.1-mini
    "gpt-4.1-nano":  1_047_576,   # https://platform.openai.com/docs/models/gpt-4.1-nano
    "gpt-4o":          128_000,   # https://platform.openai.com/docs/models/gpt-4o
    "gpt-4o-mini":     128_000,   # https://platform.openai.com/docs/models/gpt-4o-mini
}

_MAX_OUTPUT_TOKENS: dict[str, int] = {
    "gpt-4.1":       32_768,
    "gpt-4.1-mini":  32_768,
    "gpt-4.1-nano":  32_768,
    "gpt-4o":        16_384,
    "gpt-4o-mini":   16_384,
}

_DEFAULT_CONTEXT_LIMIT = 128_000
_DEFAULT_MAX_OUTPUT = 16_384

_MARGIN_TOKENS = 64
_MIN_COMPLETION_TOKENS = 32
_TRUNCATION_NOTE = "\n\n[... truncated to fit the model context window ...]"


def _lookup(table: dict[str, int], model: str, default: int) -> int:
    m = (model or "").lower().strip()
    if m in table:
        return table[m]
    for key, val in sorted(table.items(), key=lambda kv: -len(kv[0])):
        if m.startswith(key):
            return val
    return default


def openai_context_limit(model: str) -> int:
    return _lookup(_OPENAI_CONTEXT_LIMIT, model, _DEFAULT_CONTEXT_LIMIT)


def openai_max_output_tokens(model: str) -> int:
    return _lookup(_MAX_OUTPUT_TOKENS, model, _DEFAULT_MAX_OUTPUT)


def _rough_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    total = 0
    for msg in messages:
        total += 4
        c = msg.get("content")
        if isinstance(c, str):
            total += _rough_tokens(c)
        elif isinstance(c, list):
            total += _rough_tokens(json.dumps(c, default=str))
        else:
            total += _rough_tokens(str(c))
        tcs = msg.get("tool_calls")
        if tcs:
            total += _rough_tokens(json.dumps(tcs, default=str))
    return total


def estimate_tools_tokens(tools: list[dict[str, Any]] | None) -> int:
    if not tools:
        return 0
    return _rough_tokens(json.dumps(tools, default=str)) + 8


def _shallow_copy_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in messages:
        mc = dict(m)
        out.append(mc)
    return out


def apply_openai_context_limits(
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    max_tokens: int | None,
) -> tuple[list[dict[str, Any]], int | None]:
    """Return (messages, max_tokens) adjusted so the request fits the model context window.

    - Clamps max_tokens down when the prompt + tools consume most of the window.
    - If still over limit, truncates the system prompt (long KB) and/or drops oldest history.
    """
    limit = openai_context_limit(model)
    msgs = _shallow_copy_messages(messages)
    tools_tok = estimate_tools_tokens(tools)

    def prompt_part() -> int:
        return estimate_messages_tokens(msgs) + tools_tok

    # Budget completion using client request; OpenAI counts reserved completion toward total.
    requested_completion = max_tokens if max_tokens is not None else None

    def fits(completion_cap: int | None) -> bool:
        pt = prompt_part()
        if completion_cap is None:
            # Without max_tokens, API still needs headroom; assume up to 4096 completion.
            return pt + 4096 + _MARGIN_TOKENS <= limit
        return pt + completion_cap + _MARGIN_TOKENS <= limit

    # Phase 1: clamp completion
    adjusted_max: int | None = requested_completion
    if adjusted_max is not None:
        room = limit - prompt_part() - _MARGIN_TOKENS
        if room < adjusted_max:
            new_cap = max(_MIN_COMPLETION_TOKENS, room)
            if new_cap < adjusted_max:
                logger.info(
                    "openai_max_tokens_clamped",
                    model=model,
                    requested=adjusted_max,
                    clamped=new_cap,
                    context_limit=limit,
                    estimated_prompt_tokens=prompt_part(),
                )
            adjusted_max = new_cap

    def effective_completion_budget() -> int:
        if adjusted_max is not None:
            return adjusted_max
        return min(
            4096,
            max(_MIN_COMPLETION_TOKENS, limit - prompt_part() - _MARGIN_TOKENS),
        )

    iterations = 0
    while prompt_part() + effective_completion_budget() + _MARGIN_TOKENS > limit and iterations < 80:
        iterations += 1
        if msgs and msgs[0].get("role") == "system":
            content = msgs[0].get("content", "")
            if isinstance(content, str) and len(content) > 1500:
                cut = int(len(content) * 0.82)
                msgs[0]["content"] = content[:cut].rstrip() + _TRUNCATION_NOTE
                logger.warning(
                    "openai_system_prompt_truncated",
                    model=model,
                    new_chars=len(msgs[0]["content"]),
                    context_limit=limit,
                )
                continue
        if len(msgs) > 2:
            # Drop oldest turn after system (preserve last user message)
            del msgs[1]
            logger.warning("openai_history_dropped_oldest", model=model, context_limit=limit)
            continue
        if msgs and msgs[0].get("role") == "system":
            content = msgs[0].get("content", "")
            if isinstance(content, str) and len(content) > 400:
                msgs[0]["content"] = content[:400].rstrip() + _TRUNCATION_NOTE
                continue
        break

    # Re-clamp completion after trims
    if adjusted_max is not None:
        room = limit - prompt_part() - _MARGIN_TOKENS
        adjusted_max = max(_MIN_COMPLETION_TOKENS, min(adjusted_max, room))

    ec = effective_completion_budget()
    if prompt_part() + ec + _MARGIN_TOKENS > limit:
        logger.warning(
            "openai_context_may_still_exceed",
            model=model,
            estimated_prompt_tokens=prompt_part(),
            completion=adjusted_max,
            effective_completion_budget=ec,
            context_limit=limit,
        )

    return msgs, adjusted_max
