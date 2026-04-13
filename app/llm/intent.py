"""LLM-based intent classifier — replaces all static regex patterns.

Classifies a user message into one of:
  - greeting:     "hi", "hello", "how are you", "namaste", typos, any language
  - chitchat:     "ok", "thanks", "bye", "I'm fine", filler responses
  - lang_switch:  "can we talk in hindi", "reply in Spanish"
  - follow_up:    user asking about something ALREADY retrieved or stated in the
                  recent conversation history — skip RAG, answer directly from history
  - knowledge:    any message that needs RAG / knowledge base lookup

Returns structured intent with optional language preference.
Uses gpt-4o-mini for speed (~200ms) and Redis caching for repeated messages.
follow_up intents are never cached (context-dependent).
"""

import asyncio
import json
import hashlib
from dataclasses import dataclass

from app.config import settings
from app.llm.client import get_openai_client
from app.observability.logging import get_logger

logger = get_logger(__name__)

_CLASSIFY_SYSTEM = (
    "You are a message intent classifier for a multi-tenant SaaS chatbot. "
    "Classify the user's message into exactly one category.\n\n"
    "Categories:\n"
    "- greeting: greetings, hellos, how-are-you in ANY language (including typos)\n"
    "- chitchat: filler responses like ok, yes, no, thanks, bye, cool, got it, hmm\n"
    "- lang_switch: user asking to switch conversation language\n"
    "- follow_up: the user is asking about something for which the conversation history "
    "already contains the EXACT data point that answers the question — not just related "
    "or partial data. The specific value/fact must be explicitly stated verbatim.\n"
    "- knowledge: anything else — new topics, questions not yet answered, questions "
    "asking for a specific detail not explicitly present in history, OR questions where "
    "history only has negative responses like 'I don't have that information'\n\n"
    "Rules:\n"
    "- follow_up ONLY when history has an explicit, verbatim answer to the exact question.\n"
    "- When in doubt between follow_up and knowledge → choose knowledge. It is always "
    "safer to let the system re-fetch than to risk a wrong or missing answer.\n"
    "- If a previous response said 'I don't have information' on the same topic → knowledge.\n"
    "- Empty history → knowledge.\n"
    "- New topic not mentioned in history → knowledge.\n\n"
    "Return ONLY valid JSON: {\"intent\": \"<category>\", \"language\": \"<language or null>\"}\n"
    "The 'language' field should only be set for lang_switch."
)

_TIMEOUT_SEC = 3.0
_CACHE_TTL = 3600  # 1 hour


@dataclass
class MessageIntent:
    intent: str  # greeting | chitchat | lang_switch | follow_up | knowledge
    language: str | None = None

    @property
    def skip_rag(self) -> bool:
        # follow_up: answer from conversation history — no need to search KB or call tools
        return self.intent in ("greeting", "chitchat", "lang_switch", "follow_up")


async def _get_cache(key: str) -> MessageIntent | None:
    """Try to get cached intent from Redis."""
    try:
        from app.db.redis import get_redis
        redis = await get_redis()
        if redis:
            cached = await redis.get(f"intent:{key}")
            if cached:
                data = json.loads(cached)
                return MessageIntent(intent=data["intent"], language=data.get("language"))
    except Exception:
        pass
    return None


async def _set_cache(key: str, intent: MessageIntent) -> None:
    """Cache intent in Redis."""
    try:
        from app.db.redis import get_redis
        redis = await get_redis()
        if redis:
            data = json.dumps({"intent": intent.intent, "language": intent.language})
            await redis.setex(f"intent:{key}", _CACHE_TTL, data)
    except Exception:
        pass


def _cache_key(message: str) -> str:
    """Normalize message for cache lookup."""
    normalized = message.strip().lower()
    return hashlib.md5(normalized.encode()).hexdigest()


def _build_history_snippet(
    chat_history: list[dict] | None,
    max_chars: int = 4000,
    per_message_cap: int = 300,
) -> str:
    """Build a compact history string for the intent classifier.

    Uses a character budget (not a message count) so the FULL conversation
    history is visible in long sessions. Messages are collected newest-first
    until the budget is exhausted, then reversed for chronological display.
    This ensures the classifier always sees data retrieved in earlier turns
    even when many "I'm sorry" messages follow.
    """
    if not chat_history:
        return ""

    collected: list[str] = []
    budget = max_chars

    for msg in reversed(chat_history):
        role = msg.get("role", "")
        if role not in ("user", "assistant", "human"):
            continue
        label = "Assistant" if role in ("assistant", "human") else "User"
        content = str(msg.get("content", ""))[:per_message_cap]
        line = f"{label}: {content}"
        if budget - len(line) < 0:
            break
        collected.append(line)
        budget -= len(line)

    return "\n".join(reversed(collected))


async def classify_intent(
    message: str,
    chat_history: list[dict] | None = None,
) -> tuple[MessageIntent, int]:
    """Classify user message intent using LLM with Redis caching.

    Returns (intent, tokens_used). Tokens are 0 on cache hit or early return.

    Fast path: cached results return in <1ms (only for messages without history context).
    LLM path: gpt-4o-mini classification in ~200-500ms.
    Fallback: returns 'knowledge' intent (safe default — always searches).

    When chat_history is provided, the classifier can detect follow_up intent
    (user asking about something already in the recent conversation).
    follow_up results are NOT cached since they are context-dependent.
    """
    stripped = message.strip()
    if not stripped:
        return MessageIntent(intent="greeting"), 0

    # Only use cache when no history context (history changes the classification)
    history_snippet = _build_history_snippet(chat_history)
    use_cache = not history_snippet

    if use_cache:
        cache_key = _cache_key(stripped)
        cached = await _get_cache(cache_key)
        if cached:
            return cached, 0

    try:
        client = get_openai_client()

        # Include history snippet in the user turn so classifier can detect follow_up
        user_content = stripped
        if history_snippet:
            user_content = (
                f"Recent conversation:\n{history_snippet}\n\n"
                f"New user message: {stripped}"
            )

        resp = await asyncio.wait_for(
            client.chat.completions.create(
                model=settings.query_rewrite_model,
                messages=[
                    {"role": "system", "content": _CLASSIFY_SYSTEM},
                    {"role": "user", "content": user_content},
                ],
                max_tokens=40,
                temperature=0.0,
            ),
            timeout=_TIMEOUT_SEC,
        )

        usage = resp.usage
        tokens_used = 0
        if usage:
            tokens_used = (getattr(usage, "prompt_tokens", 0) or 0) + (getattr(usage, "completion_tokens", 0) or 0)

        raw = (resp.choices[0].message.content or "").strip()

        if raw.startswith("```"):
            raw = raw.strip("`").strip()
            if raw.startswith("json"):
                raw = raw[4:].strip()

        data = json.loads(raw)
        intent_str = data.get("intent", "knowledge")
        if intent_str not in ("greeting", "chitchat", "lang_switch", "follow_up", "knowledge"):
            intent_str = "knowledge"

        result = MessageIntent(
            intent=intent_str,
            language=data.get("language"),
        )

        logger.debug(
            "intent_classified",
            message=stripped[:60],
            intent=result.intent,
            language=result.language,
            has_history=bool(history_snippet),
        )

        # Cache only non-context-dependent intents
        if use_cache and result.intent != "follow_up":
            await _set_cache(cache_key, result)

        return result, tokens_used

    except asyncio.TimeoutError:
        logger.warning("intent_classify_timeout", message=stripped[:60])
    except (json.JSONDecodeError, ValueError) as e:
        raw_snippet = raw[:100] if "raw" in locals() else ""
        logger.warning("intent_classify_parse_error", error=str(e), raw=raw_snippet)
    except Exception as e:
        logger.warning("intent_classify_failed", error=str(e))

    return MessageIntent(intent="knowledge"), 0
