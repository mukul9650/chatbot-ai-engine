"""Conversation memory: compress long chat histories to stay within LLM context limits.

When chat_history exceeds a threshold, older turns are summarized into a concise
paragraph, keeping only recent turns verbatim. This prevents context overflow
while preserving conversation continuity.
"""

import asyncio

from app.config import settings
from app.llm.client import get_openai_client
from app.observability.logging import get_logger

logger = get_logger(__name__)

_SUMMARIZE_SYSTEM = (
    "Summarize the following conversation between a user and an assistant into a "
    "brief paragraph (3-5 sentences). Preserve key facts, decisions, topics discussed, "
    "and any language preference. Do NOT add information not present in the conversation."
)

MAX_HISTORY_TURNS = 10
RECENT_TURNS_TO_KEEP = 6
_TIMEOUT_SEC = 5.0


async def compress_history(chat_history: list[dict] | None) -> tuple[list[dict], int]:
    """Compress chat history if it exceeds MAX_HISTORY_TURNS.

    Returns (compressed_history, tokens_used). Tokens are 0 when no compression is needed.

    Keeps the most recent RECENT_TURNS_TO_KEEP turns verbatim and replaces
    older turns with a single summary message.
    """
    if not chat_history or len(chat_history) <= MAX_HISTORY_TURNS:
        return chat_history or [], 0

    old_turns = chat_history[:-RECENT_TURNS_TO_KEEP]
    recent_turns = chat_history[-RECENT_TURNS_TO_KEEP:]

    conversation_text = "\n".join(
        f"{'User' if h.get('role') == 'user' else 'Assistant'}: {(h.get('content') or '')[:300]}"
        for h in old_turns
    )

    try:
        client = get_openai_client()
        resp = await asyncio.wait_for(
            client.chat.completions.create(
                model=settings.query_rewrite_model,
                messages=[
                    {"role": "system", "content": _SUMMARIZE_SYSTEM},
                    {"role": "user", "content": conversation_text},
                ],
                max_tokens=200,
                temperature=0.0,
            ),
            timeout=_TIMEOUT_SEC,
        )

        usage = resp.usage
        tokens_used = 0
        if usage:
            tokens_used = (getattr(usage, "prompt_tokens", 0) or 0) + (getattr(usage, "completion_tokens", 0) or 0)

        summary = (resp.choices[0].message.content or "").strip()
        if not summary:
            return chat_history, 0

        logger.debug(
            "history_compressed",
            original_turns=len(chat_history),
            summarized_turns=len(old_turns),
            kept_turns=len(recent_turns),
        )

        compressed = [
            {"role": "system", "content": f"Summary of earlier conversation:\n{summary}"},
        ]
        compressed.extend(recent_turns)
        return compressed, tokens_used

    except asyncio.TimeoutError:
        logger.warning("history_compress_timeout")
    except Exception as e:
        logger.warning("history_compress_failed", error=str(e))

    return chat_history, 0
