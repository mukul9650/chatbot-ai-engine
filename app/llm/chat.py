"""Chat completion with retry, circuit breaker, and fallback.

Supports OpenAI and Anthropic (Claude) models via automatic provider routing.

Streaming variants:
  chat_completion_stream            — text-only, no tools (legacy)
  chat_completion_stream_with_tools — text + tool-call detection (agentic streaming)
"""

import json
from collections.abc import AsyncIterator
from typing import Any

from app.llm.client import get_openai_client
from app.llm.anthropic_client import get_anthropic_client
from app.llm.openai_context import apply_openai_context_limits
from app.llm.provider import is_anthropic
from app.llm.resilience import CircuitBreaker, with_retry, with_fallback
from app.observability.logging import get_logger

logger = get_logger(__name__)

_chat_circuit = CircuitBreaker(failure_threshold=5, recovery_timeout_sec=60.0)
_anthropic_circuit = CircuitBreaker(failure_threshold=5, recovery_timeout_sec=60.0)

FALLBACK_RESPONSE: dict[str, Any] = {
    "content": "The assistant is temporarily unavailable. Please try again in a moment.",
    "tool_calls": None,
    "finish_reason": "stop",
}

_DEFAULT_ANTHROPIC_MAX_TOKENS = 4096


# ── Helpers: Anthropic message format conversion ─────────────────

def _split_system_message(messages: list[dict]) -> tuple[str, list[dict]]:
    """Anthropic requires the system prompt as a separate parameter."""
    system_parts: list[str] = []
    user_msgs: list[dict] = []
    for m in messages:
        if m.get("role") == "system":
            system_parts.append(m.get("content", ""))
        else:
            user_msgs.append(m)
    return "\n".join(system_parts).strip(), user_msgs


def _normalize_anthropic_response(response: Any) -> dict[str, Any]:
    """Convert an Anthropic Message to the dict shape the rest of the codebase expects."""
    content = ""
    tool_calls: list[dict] = []
    for block in response.content:
        if block.type == "text":
            content = block.text
        elif block.type == "tool_use":
            tool_calls.append({
                "id": block.id,
                "name": block.name,
                "arguments": json.dumps(block.input),
            })

    usage_data = None
    if response.usage:
        usage_data = {
            "prompt_tokens": response.usage.input_tokens,
            "completion_tokens": response.usage.output_tokens,
            "total_tokens": response.usage.input_tokens + response.usage.output_tokens,
        }
    return {
        "content": content or None,
        "tool_calls": tool_calls if tool_calls else None,
        "usage": usage_data,
        "finish_reason": response.stop_reason,
    }


# ── OpenAI implementation ────────────────────────────────────────

async def _do_openai_completion(
    messages: list[dict[str, Any]],
    model: str,
    tools: list[dict[str, Any]] | None,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    client = get_openai_client()
    messages, max_tokens = apply_openai_context_limits(model, messages, tools, max_tokens)
    kwargs: dict[str, Any] = {"model": model, "messages": messages}
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"
    if temperature is not None:
        kwargs["temperature"] = temperature
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    resp = await client.chat.completions.create(**kwargs)
    choice = resp.choices[0] if resp.choices else None
    if not choice:
        return {"content": None, "tool_calls": None, "usage": None, "finish_reason": None}
    tool_calls = []
    for tc in choice.message.tool_calls or []:
        tool_calls.append({
            "id": tc.id,
            "name": tc.function.name if hasattr(tc.function, "name") else getattr(tc.function, "name", ""),
            "arguments": tc.function.arguments if hasattr(tc.function, "arguments") else getattr(tc.function, "arguments", "{}"),
        })
    usage_data = None
    if resp.usage:
        usage_data = {
            "prompt_tokens": resp.usage.prompt_tokens,
            "completion_tokens": resp.usage.completion_tokens,
            "total_tokens": resp.usage.total_tokens,
        }
    return {
        "content": choice.message.content,
        "tool_calls": tool_calls if tool_calls else None,
        "usage": usage_data,
        "finish_reason": choice.finish_reason,
    }


# ── Anthropic implementation ─────────────────────────────────────

async def _do_anthropic_completion(
    messages: list[dict[str, str]],
    model: str,
    tools: list[dict[str, Any]] | None,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    client = get_anthropic_client()
    system_prompt, user_messages = _split_system_message(messages)

    kwargs: dict[str, Any] = {
        "model": model,
        "messages": user_messages,
        "max_tokens": max_tokens or _DEFAULT_ANTHROPIC_MAX_TOKENS,
    }
    if system_prompt:
        kwargs["system"] = system_prompt
    if tools:
        kwargs["tools"] = tools
    if temperature is not None:
        kwargs["temperature"] = temperature

    resp = await client.messages.create(**kwargs)
    return _normalize_anthropic_response(resp)


# ── Public API ───────────────────────────────────────────────────

async def chat_completion(
    messages: list[dict[str, str]],
    model: str = "gpt-4o-mini",
    tools: list[dict[str, Any]] | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    """Chat completion with timeout, retry (exponential backoff), and circuit breaker.

    Automatically routes to OpenAI or Anthropic based on model name.
    """
    if is_anthropic(model):
        async def _call_anthropic() -> dict[str, Any]:
            return await _anthropic_circuit.call(
                lambda: with_retry(
                    lambda: _do_anthropic_completion(messages, model, tools, temperature, max_tokens),
                    max_retries=3,
                    timeout_sec=30.0,
                )
            )
        return await with_fallback(_call_anthropic, FALLBACK_RESPONSE)

    async def _call_openai() -> dict[str, Any]:
        return await _chat_circuit.call(
            lambda: with_retry(
                lambda: _do_openai_completion(messages, model, tools, temperature, max_tokens),
                max_retries=3,
                timeout_sec=30.0,
            )
        )
    return await with_fallback(_call_openai, FALLBACK_RESPONSE)


async def chat_completion_stream(
    messages: list[dict[str, str]],
    model: str = "gpt-4o-mini",
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> AsyncIterator[str]:
    """Stream chat completion (no tools). Yields content deltas.

    Routes to OpenAI or Anthropic based on model name.
    """
    if is_anthropic(model):
        async for delta in _anthropic_stream(messages, model, temperature, max_tokens):
            yield delta
        return

    async for delta in _openai_stream(messages, model, temperature, max_tokens):
        yield delta


async def _openai_stream(
    messages: list[dict[str, Any]],
    model: str,
    temperature: float | None,
    max_tokens: int | None,
) -> AsyncIterator[str]:
    client = get_openai_client()
    messages, max_tokens = apply_openai_context_limits(model, messages, None, max_tokens)
    kwargs: dict[str, Any] = {"model": model, "messages": messages, "stream": True}
    if temperature is not None:
        kwargs["temperature"] = temperature
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    try:
        stream = await client.chat.completions.create(**kwargs)
        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
    except Exception:
        yield FALLBACK_RESPONSE.get("content", "")


async def _anthropic_stream(
    messages: list[dict[str, str]],
    model: str,
    temperature: float | None,
    max_tokens: int | None,
) -> AsyncIterator[str]:
    client = get_anthropic_client()
    system_prompt, user_messages = _split_system_message(messages)

    kwargs: dict[str, Any] = {
        "model": model,
        "messages": user_messages,
        "max_tokens": max_tokens or _DEFAULT_ANTHROPIC_MAX_TOKENS,
    }
    if system_prompt:
        kwargs["system"] = system_prompt
    if temperature is not None:
        kwargs["temperature"] = temperature

    try:
        async with client.messages.stream(**kwargs) as stream:
            async for text in stream.text_stream:
                yield text
    except Exception:
        yield FALLBACK_RESPONSE.get("content", "")


# ── Streaming WITH tool-call detection ──────────────────────────
#
# Yields 3-tuple: (text_delta, tool_calls, finish_reason)
#   - text token:      (delta_str,  None,       None)
#   - tool calls done: ("",         [call,...], "tool_calls")
#   - stream complete: ("",         None,       "stop")
#
# The agent loop uses this to stream text to the client while detecting
# when the LLM needs to call a tool, executing it, then continuing.
# ─────────────────────────────────────────────────────────────────

StreamItem = tuple[str, list[dict] | None, str | None]


async def chat_completion_stream_with_tools(
    messages: list[dict],
    model: str = "gpt-4o-mini",
    tools: list[dict[str, Any]] | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> AsyncIterator[StreamItem]:
    """Stream chat completion with tool-call interception.

    Yields (text_delta, None, None) for each text token.
    Yields ("", tool_calls, "tool_calls") when the LLM requests tool execution.
    Yields ("", None, "stop") when the stream ends with a complete text answer.

    For Anthropic: falls back to non-streaming for tool rounds (complexity/parity).
    """
    if is_anthropic(model):
        async for item in _anthropic_stream_with_tools(messages, model, tools, temperature, max_tokens):
            yield item
        return

    async for item in _openai_stream_with_tools(messages, model, tools, temperature, max_tokens):
        yield item


async def _openai_stream_with_tools(
    messages: list[dict],
    model: str,
    tools: list[dict[str, Any]] | None,
    temperature: float | None,
    max_tokens: int | None,
) -> AsyncIterator[StreamItem]:
    """OpenAI native streaming with tool-call delta accumulation."""
    client = get_openai_client()
    messages, max_tokens = apply_openai_context_limits(model, messages, tools, max_tokens)
    kwargs: dict[str, Any] = {"model": model, "messages": messages, "stream": True}
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"
    if temperature is not None:
        kwargs["temperature"] = temperature
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens

    # Accumulate tool call deltas: index → {id, name, arguments}
    tool_calls_acc: dict[int, dict] = {}
    finish_reason: str | None = None

    try:
        stream = await client.chat.completions.create(**kwargs)
        async for chunk in stream:
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            delta = choice.delta
            finish_reason = choice.finish_reason or finish_reason

            # Yield text token immediately
            if delta.content:
                yield (delta.content, None, None)

            # Accumulate tool call deltas
            if delta.tool_calls:
                for tc_delta in delta.tool_calls:
                    idx = tc_delta.index
                    if idx not in tool_calls_acc:
                        tool_calls_acc[idx] = {"id": "", "name": "", "arguments": ""}
                    if tc_delta.id:
                        tool_calls_acc[idx]["id"] = tc_delta.id
                    if tc_delta.function:
                        if tc_delta.function.name:
                            tool_calls_acc[idx]["name"] += tc_delta.function.name
                        if tc_delta.function.arguments:
                            tool_calls_acc[idx]["arguments"] += tc_delta.function.arguments

        # Stream exhausted — emit terminal event
        if finish_reason == "tool_calls" and tool_calls_acc:
            tool_calls = [tool_calls_acc[i] for i in sorted(tool_calls_acc)]
            yield ("", tool_calls, "tool_calls")
        else:
            yield ("", None, "stop")

    except Exception as exc:
        logger.warning("openai_stream_with_tools_error", error=str(exc)[:200])
        yield (FALLBACK_RESPONSE.get("content", ""), None, "stop")


async def _anthropic_stream_with_tools(
    messages: list[dict],
    model: str,
    tools: list[dict[str, Any]] | None,
    temperature: float | None,
    max_tokens: int | None,
) -> AsyncIterator[StreamItem]:
    """Anthropic native streaming using the content_block event protocol.

    Anthropic's streaming API emits structured events for each content block.
    This implementation processes them in a single streaming pass:

    Event flow:
      content_block_start  (type=text)      → begin text block
      content_block_delta  (text_delta)      → yield text token to client
      content_block_start  (type=tool_use)  → begin tool block, record id+name
      content_block_delta  (input_json_delta)→ accumulate tool arguments JSON
      content_block_stop                    → block complete
      message_delta        (stop_reason)    → "end_turn" or "tool_use"

    When stop_reason == "tool_use": emit accumulated tool calls.
    When stop_reason == "end_turn":  emit stop signal.

    Uses .type attribute checks (not isinstance) for SDK version resilience.
    """
    client = get_anthropic_client()
    system_prompt, user_messages = _split_system_message(messages)

    kwargs: dict[str, Any] = {
        "model": model,
        "messages": user_messages,
        "max_tokens": max_tokens or _DEFAULT_ANTHROPIC_MAX_TOKENS,
    }
    if system_prompt:
        kwargs["system"] = system_prompt
    if tools:
        kwargs["tools"] = tools
    if temperature is not None:
        kwargs["temperature"] = temperature

    # Track tool_use content blocks by block index: idx → {id, name, partial_json}
    tool_blocks: dict[int, dict[str, str]] = {}
    stop_reason: str | None = None

    try:
        async with client.messages.stream(**kwargs) as stream:
            async for event in stream:
                etype: str = getattr(event, "type", "")

                # ── content_block_start ──────────────────────────
                if etype == "content_block_start":
                    block = getattr(event, "content_block", None)
                    if block is None:
                        continue
                    btype = getattr(block, "type", "")
                    if btype == "tool_use":
                        tool_blocks[event.index] = {
                            "id": getattr(block, "id", ""),
                            "name": getattr(block, "name", ""),
                            "partial_json": "",
                        }

                # ── content_block_delta ──────────────────────────
                elif etype == "content_block_delta":
                    delta = getattr(event, "delta", None)
                    if delta is None:
                        continue
                    dtype = getattr(delta, "type", "")

                    if dtype == "text_delta":
                        text = getattr(delta, "text", "") or ""
                        if text:
                            yield (text, None, None)

                    elif dtype == "input_json_delta":
                        partial = getattr(delta, "partial_json", "") or ""
                        idx = getattr(event, "index", -1)
                        if partial and idx in tool_blocks:
                            tool_blocks[idx]["partial_json"] += partial

                # ── message_delta (carries stop_reason) ──────────
                elif etype == "message_delta":
                    msg_delta = getattr(event, "delta", None)
                    if msg_delta is not None:
                        stop_reason = getattr(msg_delta, "stop_reason", stop_reason)

        # ── Post-stream: emit terminal event ─────────────────────
        if stop_reason == "tool_use" and tool_blocks:
            tool_calls: list[dict] = []
            for idx in sorted(tool_blocks):
                blk = tool_blocks[idx]
                raw_json = blk["partial_json"] or "{}"
                try:
                    parsed = json.loads(raw_json)
                    arguments = json.dumps(parsed)
                except json.JSONDecodeError:
                    # Partial JSON can happen on network interruption — pass raw
                    arguments = raw_json
                tool_calls.append({
                    "id": blk["id"],
                    "name": blk["name"],
                    "arguments": arguments,
                })
            logger.debug(
                "anthropic_stream_tool_calls",
                num_tools=len(tool_calls),
                names=[t["name"] for t in tool_calls],
            )
            yield ("", tool_calls, "tool_calls")
        else:
            yield ("", None, "stop")

    except Exception as exc:
        logger.warning("anthropic_stream_with_tools_error", error=str(exc)[:200])
        yield (FALLBACK_RESPONSE.get("content", ""), None, "stop")
