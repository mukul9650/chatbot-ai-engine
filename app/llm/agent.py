"""Agent loop: plan → tools → LLM → response.

Two execution modes:
  run_agent        — non-streaming, returns complete result dict
  run_agent_stream — streaming, yields text deltas + optional end metadata

Both modes support OpenAI and Anthropic (Claude) with their respective
tool-calling conventions. Tool rounds always complete before the next LLM call.

Streaming behaviour:
  • Tool rounds: text + tool_calls are captured, tools executed, loop continues.
  • Final answer: text tokens are yielded to the caller in real time.
  • Caller receives ("delta_text", None) during streaming and ("", end_meta) when done.
"""

import asyncio
import json
import time
from collections.abc import AsyncIterator
from typing import Any

from app.llm.chat import chat_completion, chat_completion_stream_with_tools
from app.llm.provider import is_anthropic
from app.llm.tools.base import BaseTool
from app.observability.logging import get_logger

logger = get_logger(__name__)

_TOOL_TIMEOUT_SEC = 15.0
_MAX_TOOL_RESULT_CHARS = 16_000


# ── Non-streaming agent loop ─────────────────────────────────────

async def run_agent(
    messages: list[dict[str, str]],
    model: str,
    tools: list[BaseTool],
    tool_executor: dict[str, BaseTool],
    max_tool_rounds: int = 5,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    """Run agent loop: LLM may call tools; execute and re-call until done.

    Automatically uses the correct tool schema and message format for
    OpenAI or Anthropic based on the model name.
    """
    anthropic = is_anthropic(model)
    tool_schemas = [t.to_anthropic_schema() if anthropic else t.to_openai_schema() for t in tools]
    current = list(messages)
    has_search = "search" in tool_executor
    did_nudge = False

    for round_num in range(max_tool_rounds):
        out = await chat_completion(
            messages=current,
            model=model,
            tools=tool_schemas if tool_schemas else None,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        content = out.get("content")
        tool_calls = out.get("tool_calls") or []

        if not tool_calls:
            if round_num == 0 and has_search and not did_nudge:
                reply_lower = (content or "").lower()
                looks_like_refusal = any(p in reply_lower for p in (
                    "don't have", "do not have", "don't know", "no information",
                    "not available", "cannot find", "couldn't find",
                    "reach out to support", "contact support",
                ))
                if looks_like_refusal:
                    logger.info("agent_search_nudge", round=1, reason="LLM refused without searching; retrying")
                    current.append({
                        "role": "user",
                        "content": (
                            "[SYSTEM] You answered without searching. "
                            "You MUST call the search tool before saying you don't have information. "
                            "Please search now and answer based on the results."
                        ),
                    })
                    did_nudge = True
                    continue
            return {"content": content or "", "tool_calls_used": [], "usage": out.get("usage")}

        tool_results = await _execute_tools(tool_calls, tool_executor)

        if anthropic:
            _append_anthropic_turn(current, content, tool_calls, tool_results)
        else:
            _append_openai_turn(current, content, tool_calls, tool_results)

    return {"content": "Max tool rounds reached.", "tool_calls_used": [], "usage": None}


# ── Streaming agent loop ─────────────────────────────────────────

async def run_agent_stream(
    messages: list[dict[str, str]],
    model: str,
    tools: list[BaseTool],
    tool_executor: dict[str, BaseTool],
    max_tool_rounds: int = 5,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> AsyncIterator[tuple[str, dict | None]]:
    """Streaming agent loop.

    Yields:
      (text_delta, None)   — a text token to forward to the client
      ("", end_metadata)   — stream complete; end_metadata contains timing info

    Tool rounds run silently (no streaming) — only the final text answer streams.
    This matches real-world agent UX: the user sees text appear after tool work.
    """
    anthropic = is_anthropic(model)
    tool_schemas = [t.to_anthropic_schema() if anthropic else t.to_openai_schema() for t in tools]
    current = list(messages)
    start = time.monotonic()
    total_tool_calls_used: list[str] = []
    has_search = "search" in tool_executor
    did_nudge = False

    for round_num in range(max_tool_rounds):
        accumulated_text: list[str] = []
        accumulated_tool_calls: list[dict] = []
        finish_reason: str | None = None

        # On round 0 when search is available, buffer text instead of
        # streaming it immediately.  If the LLM skips search and returns
        # a refusal, we discard the buffer, inject a nudge, and retry.
        # This avoids the user seeing "I don't have info…" before the
        # real answer.
        buffer_round = (round_num == 0 and has_search and not did_nudge)

        async for delta, tool_calls, fr in chat_completion_stream_with_tools(
            messages=current,
            model=model,
            tools=tool_schemas if tool_schemas else None,
            temperature=temperature,
            max_tokens=max_tokens,
        ):
            finish_reason = fr or finish_reason

            if delta:
                accumulated_text.append(delta)
                if not buffer_round:
                    yield (delta, None)

            if tool_calls is not None:
                accumulated_tool_calls = tool_calls

        # ── Post-stream: decide what happened ────────────────────
        if finish_reason == "tool_calls" and accumulated_tool_calls:
            content_so_far = "".join(accumulated_text) or None

            logger.info(
                "agent_stream_tool_round",
                round=round_num + 1,
                tools=[tc.get("name") for tc in accumulated_tool_calls],
                tool_args=[{"name": tc.get("name"), "args": tc.get("arguments", "{}")[:200]} for tc in accumulated_tool_calls],
            )

            tool_results = await _execute_tools(accumulated_tool_calls, tool_executor)
            total_tool_calls_used.extend(tc.get("name", "") for tc in accumulated_tool_calls)

            if anthropic:
                _append_anthropic_turn(current, content_so_far, accumulated_tool_calls, tool_results)
            else:
                _append_openai_turn(current, content_so_far, accumulated_tool_calls, tool_results)

            continue

        # ── Round 0 guard: LLM skipped search — nudge and retry ──
        if buffer_round and not total_tool_calls_used:
            reply_text = "".join(accumulated_text).lower()
            looks_like_refusal = any(p in reply_text for p in (
                "don't have", "do not have", "don't know", "no information",
                "not available", "cannot find", "couldn't find",
                "reach out to support", "contact support",
            ))
            if looks_like_refusal:
                logger.info(
                    "agent_search_nudge",
                    round=round_num + 1,
                    reason="LLM refused without calling search; retrying",
                )
                current.append({
                    "role": "user",
                    "content": (
                        "[SYSTEM] You answered without searching. "
                        "You MUST call the search tool before saying you don't have information. "
                        "Please search now and answer based on the results."
                    ),
                })
                did_nudge = True
                continue
            # Not a refusal — flush the buffered text to the client
            for chunk in accumulated_text:
                yield (chunk, None)

        # ── Stream finished with a text answer ───────────────────
        elapsed_ms = round((time.monotonic() - start) * 1000, 1)
        logger.info(
            "agent_stream_complete",
            rounds=round_num + 1,
            tools_used=total_tool_calls_used,
            finish_reason=finish_reason,
            elapsed_ms=elapsed_ms,
        )
        yield ("", {
            "latency_ms": elapsed_ms,
            "tool_calls_used": total_tool_calls_used,
            "rounds": round_num + 1,
        })
        return

    # Max rounds exhausted — emit end metadata
    elapsed_ms = round((time.monotonic() - start) * 1000, 1)
    yield ("", {
        "latency_ms": elapsed_ms,
        "tool_calls_used": total_tool_calls_used,
        "rounds": max_tool_rounds,
        "warning": "max_tool_rounds_reached",
    })


# ── Tool execution helpers ────────────────────────────────────────

async def _execute_tools(
    tool_calls: list[dict],
    tool_executor: dict[str, BaseTool],
) -> list[tuple[dict, str]]:
    """Execute each tool call concurrently and return (call, result_str) pairs."""
    async def _run_one(tc: dict) -> tuple[dict, str]:
        name = tc.get("name")
        args = tc.get("arguments", "{}")
        try:
            args = json.loads(args) if isinstance(args, str) else args
        except json.JSONDecodeError:
            args = {}

        tool = tool_executor.get(name)
        try:
            if tool:
                raw_result = await asyncio.wait_for(tool.run(**args), timeout=_TOOL_TIMEOUT_SEC)
            else:
                raw_result = f"Tool '{name}' is not available."
        except asyncio.TimeoutError:
            logger.warning("tool_timeout", tool=name, timeout=_TOOL_TIMEOUT_SEC)
            raw_result = f"Tool '{name}' timed out after {_TOOL_TIMEOUT_SEC}s."
        except Exception as exc:
            logger.warning("tool_error", tool=name, error=str(exc)[:200])
            raw_result = f"Tool '{name}' failed: {str(exc)[:100]}"

        return tc, str(raw_result)[:_MAX_TOOL_RESULT_CHARS]

    return list(await asyncio.gather(*(_run_one(tc) for tc in tool_calls)))


def _append_openai_turn(
    messages: list[dict],
    content: str | None,
    tool_calls: list[dict],
    tool_results: list[tuple[dict, str]],
) -> None:
    """Append OpenAI-format assistant + tool messages."""
    oai_tool_calls = [
        {
            "id": tc.get("id"),
            "type": "function",
            "function": {"name": tc.get("name"), "arguments": tc.get("arguments", "{}")},
        }
        for tc in tool_calls
    ]
    messages.append({"role": "assistant", "content": content or "", "tool_calls": oai_tool_calls})
    for tc, result_str in tool_results:
        messages.append({"role": "tool", "tool_call_id": tc.get("id"), "content": result_str})


def _append_anthropic_turn(
    messages: list[dict],
    content: str | None,
    tool_calls: list[dict],
    tool_results: list[tuple[dict, str]],
) -> None:
    """Append Anthropic-format assistant + user(tool_result) messages."""
    assistant_content: list[dict] = []
    if content:
        assistant_content.append({"type": "text", "text": content})
    for tc in tool_calls:
        args = tc.get("arguments", "{}")
        parsed = json.loads(args) if isinstance(args, str) else args
        assistant_content.append({
            "type": "tool_use",
            "id": tc.get("id"),
            "name": tc.get("name"),
            "input": parsed,
        })
    messages.append({"role": "assistant", "content": assistant_content})

    tool_result_blocks: list[dict] = [
        {
            "type": "tool_result",
            "tool_use_id": tc.get("id"),
            "content": result_str,
        }
        for tc, result_str in tool_results
    ]
    messages.append({"role": "user", "content": tool_result_blocks})
