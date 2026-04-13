"""Query rewriter: converts a conversational message into a standalone search query.

Before embedding, we rewrite the user's message using recent chat history so that
pronouns ("it", "that") and continuations ("tell me more") resolve into an explicit
search query the vector store can match against.
"""

import asyncio
from typing import Any

from app.config import settings
from app.llm.client import get_openai_client
from app.observability.logging import get_logger

logger = get_logger(__name__)

_REWRITE_SYSTEM = (
    "You are a search query rewriter. Given a conversation and the user's latest message, "
    "rewrite it as a single standalone search query that captures the full intent. "
    "Rules:\n"
    "- Output ONLY the rewritten query, nothing else.\n"
    "- Resolve pronouns and references using conversation context.\n"
    "- Keep the query concise (under 30 words).\n"
    "- If the message is already a clear standalone question, return it as-is.\n"
    "- Preserve the original language of the user's message."
)

_TIMEOUT_SEC = 5.0


async def rewrite_query(
    message: str,
    chat_history: list[dict[str, str]] | None = None,
) -> tuple[str, int]:
    """Rewrite a conversational message into a standalone search query.

    Returns (rewritten_query, tokens_used). Tokens are 0 when no LLM call is made.

    Returns the original message unchanged if:
    - Rewriting is disabled in settings
    - No chat history to resolve against
    - The LLM call fails or times out
    """
    if not settings.query_rewrite_enabled:
        return message, 0

    if not chat_history or len(chat_history) < 2:
        return message, 0

    words = message.strip().split()
    if len(words) >= 8:
        has_pronoun = any(w.lower() in ("it", "its", "this", "that", "they", "them", "those", "these", "more") for w in words)
        if not has_pronoun:
            return message, 0

    recent = chat_history[-6:]
    history_text = "\n".join(
        f"{'User' if h.get('role') == 'user' else 'Assistant'}: {h.get('content', '')[:200]}"
        for h in recent
    )

    try:
        client = get_openai_client()
        resp = await asyncio.wait_for(
            client.chat.completions.create(
                model=settings.query_rewrite_model,
                messages=[
                    {"role": "system", "content": _REWRITE_SYSTEM},
                    {"role": "user", "content": f"Conversation:\n{history_text}\n\nLatest message: {message}\n\nRewritten query:"},
                ],
                max_tokens=60,
                temperature=0.0,
            ),
            timeout=_TIMEOUT_SEC,
        )

        usage = resp.usage
        tokens_used = 0
        if usage:
            tokens_used = (getattr(usage, "prompt_tokens", 0) or 0) + (getattr(usage, "completion_tokens", 0) or 0)

        rewritten = (resp.choices[0].message.content or "").strip().strip('"').strip("'")
        if rewritten and 3 < len(rewritten) < 300:
            logger.debug("query_rewritten", original=message, rewritten=rewritten)
            return rewritten, tokens_used
    except asyncio.TimeoutError:
        logger.warning("query_rewrite_timeout", message=message[:100])
    except Exception as e:
        logger.warning("query_rewrite_failed", error=str(e))

    return message, 0
