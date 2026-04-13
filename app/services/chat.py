"""Chat service: full agentic RAG pipeline.

Architecture:
  1. Intent classification — skip RAG entirely for greetings/chitchat/lang-switch
  2. Long-context fallback  — for small KBs, inject the whole KB; no search tool needed
  3. Agentic RAG            — LLM decides when/what to search via SearchTool
     • No pre-retrieval. The agent calls search() on demand.
     • Up to 3 search calls per response (system-prompt enforced).
     • Self-critique built into the prompt: "search again if result is incomplete".
  4. Streaming agent loop   — real-time text streaming, tool rounds run silently
"""

import asyncio
import re
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass

from app.config import settings
from app.db.session import get_session
from app.llm.embeddings import embed_single
from app.llm.agent import run_agent, run_agent_stream
from app.llm.intent import classify_intent, MessageIntent
from app.llm.memory import compress_history
from app.llm.tools.base import BaseTool
from app.llm.tools.search import SearchTool
from app.llm.tools.http_api import HttpApiCallerTool
from app.llm.tools.calculator import CalculatorTool
from app.schemas.chat import ToolConfigItem

# ── Internal tools: always injected for every agent, no binding required ──
# Add new engine-level tools here; they auto-activate across all tenants.
_INTERNAL_TOOLS: list[BaseTool] = [
    CalculatorTool(),
]
from app.services.retrieval import PgVectorStore
from app.services import usage as usage_service
from app.services.response_cache import get_cached, set_cached
from app.observability.logging import get_logger
from app.observability.metrics import record_chat_latency
from app.observability.tracing import span

logger = get_logger(__name__)

DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful assistant. "
    "Respond in the same language the user uses. "
    "If the user asks to converse in another language (e.g. Hindi, Spanish), "
    "say yes and reply immediately in that language—do not reply in English."
)
DEFAULT_FALLBACK = "I'm sorry, I don't have enough information to answer that question."

_DEVANAGARI = re.compile(r"[\u0900-\u097F]")
_ARABIC = re.compile(r"[\u0600-\u06FF]")
_CJK = re.compile(r"[\u4E00-\u9FFF\u3040-\u309F\u30A0-\u30FF]")

MAX_HISTORY_CHARS = 24_000  # ~6k tokens — hard cap on chat history sent to LLM


@dataclass
class ChatResult:
    reply: str
    session_id: str | None
    sources: list[dict] | None
    model: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: float | None = None


# ── Language helpers ─────────────────────────────────────────────

def _continue_language_from_history(chat_history: list[dict] | None) -> str:
    if not chat_history:
        return ""
    for h in reversed(chat_history):
        if h.get("role") == "assistant" and h.get("content"):
            content = (h.get("content") or "").strip()
            if _DEVANAGARI.search(content):
                return " The previous assistant reply was in Hindi. Reply in Hindi for this message too."
            if _ARABIC.search(content):
                return " The previous assistant reply was in Arabic. Reply in Arabic for this message too."
            if _CJK.search(content):
                return " The previous assistant reply was in the same script (Chinese/Japanese). Reply in that language too."
            break
    return ""


def _build_language_instruction(intent: MessageIntent, chat_history: list[dict] | None) -> str:
    if intent.intent == "lang_switch" and intent.language:
        return f" The user asked to use {intent.language}. You MUST reply in {intent.language} only—do not use English."
    if intent.intent == "lang_switch":
        return " The user asked to use another language. Reply in that language only, not in English."
    return _continue_language_from_history(chat_history)


# ── Prompt helpers ───────────────────────────────────────────────

def _build_form_context_str(form_context: dict | None) -> str:
    if not form_context:
        return ""
    parts = [f"  {k}: {v}" for k, v in form_context.items() if v is not None and v != ""]
    if not parts:
        return ""
    return "\n\nThe user has provided the following information:\n" + "\n".join(parts)


def _build_length_hint(max_tokens: int | None) -> str:
    if not max_tokens:
        return ""
    approx_words = max(10, max_tokens * 3 // 4)
    return (
        f"\n\nRESPONSE LENGTH CONSTRAINT: You have a strict budget of ~{max_tokens} tokens "
        f"(roughly {approx_words} words). You MUST plan your reply to fit within this limit. "
        f"Be concise. Prioritize the most important information first. "
        f"NEVER stop mid-sentence — if you are running out of space, wrap up with a complete sentence."
    )


def _build_internal_tools_instruction() -> str:
    """Inject a brief note about always-available engine capabilities.

    This section lists only tool categories, not tenant-specific tools.
    The actual tool schemas are passed to the LLM via the API — this text
    just makes the LLM aware it MUST use them rather than computing/guessing.
    """
    lines = []
    for t in _INTERNAL_TOOLS:
        lines.append(f"  \u2022 {t.description.split('.')[0]}.")
    block = "\n".join(lines)
    return (
        f"\n\n---\n"
        f"BUILT-IN CAPABILITIES (always available, use them when appropriate):\n"
        f"{block}\n"
        f"Always invoke these instead of computing or estimating manually."
    )


def _build_action_tools_instruction(action_tools: list[BaseTool]) -> str:
    """Generate a fully dynamic system prompt block for enabled action tools.

    Uses each tool's own display name + description as the sole routing signal.
    No hardcoded domain examples — correct for any SaaS tenant's toolset.
    """
    if not action_tools:
        return ""

    tool_lines = []
    for t in action_tools:
        # Each line: "• Display Name — description"
        tool_lines.append(f"  \u2022 {t._display_name}: {t.description}")

    tools_block = "\n".join(tool_lines)

    return (
        f"\n\n---\n"
        f"AVAILABLE ACTIONS:\n"
        f"{tools_block}\n\n"
        f"RULES FOR USING ACTIONS:\n"
        f"1. Read each action's description. When a user's request matches, call that action directly — "
        f"do not search the knowledge base for something an action handles.\n"
        f"2. History shortcut (only when exact): if the EXACT data the user is asking for is already "
        f"explicitly and completely stated verbatim in the conversation history above, answer from "
        f"history — skip the action call. If history has only related or partial data, call the action.\n"
        f"3. Before calling an action, verify you have every required input. If anything is missing, ask "
        f"for only that one piece, naturally. Never ask for multiple things at once.\n"
        f"4. Call the action silently — never reveal you are using any tool or system.\n"
        f"5. Present results in clear, plain language. No raw data, JSON, URLs, or technical details.\n"
        f"6. If the action result does not contain the specific field the user asked for, state clearly "
        f"that the information was not found in the retrieved data and list only what WAS returned. "
        f"Never infer, guess, or fabricate a value that is not explicitly in the action's response.\n"
        f"7. If an action fails, say you were unable to retrieve that right now and suggest trying again."
    )


def _build_system_prompt(
    base_prompt: str,
    fallback: str,
    form_context: dict | None,
    max_tokens: int | None,
    intent: MessageIntent,
    chat_history: list[dict] | None,
    full_kb_context: str | None = None,
    action_tools: list[BaseTool] | None = None,
) -> str:
    """Build the system prompt for the chosen mode.

    Long-context mode  — full KB injected; behaves like classic RAG with 100% recall.
    Agentic RAG mode   — SearchTool available; LLM decides when and what to search.
    No-KB mode         — neither (greetings, chitchat, etc.)
    Action tools       — appended to any mode when agent has enabled tool bindings.
    """
    form_str = _build_form_context_str(form_context)
    length_hint = _build_length_hint(max_tokens)
    lang_instruction = _build_language_instruction(intent, chat_history)
    action_instruction = _build_action_tools_instruction(action_tools or [])
    internal_instruction = _build_internal_tools_instruction()

    if full_kb_context:
        system_content = (
            f"{base_prompt}{form_str}"
            f"{internal_instruction}"
            f"{action_instruction}\n\n"
            f"---\nKNOWLEDGE BASE:\n"
            f"Use the knowledge base below for general questions. Read it CAREFULLY — "
            f"the answer to factual questions (names, products, roles, etc.) is usually in the text.\n"
            f"If the question was already answered in the conversation history, use that answer.\n"
            f"If the answer is genuinely not present after careful reading, say: \"{fallback}\"\n"
            f"{length_hint}\n\n"
            f"---\n{full_kb_context}\n---"
        )
    elif intent.skip_rag:
        if intent.intent == "follow_up":
            # Classifier confirmed the answer is already in the conversation history.
            # Tell the LLM to use it; action tools remain available as a fallback.
            follow_up_note = (
                "\n\n---\n"
                "The user is asking about something that may already be in this conversation.\n"
                "INSTRUCTIONS:\n"
                "1. Scan ALL previous assistant responses for any retrieved data (values, "
                "names, statuses, numbers, etc.) that directly answers this question.\n"
                "2. If history contains the exact data point → answer from it confidently. "
                "If the user's wording differs slightly from what was retrieved, provide "
                "the closest matching field and clarify.\n"
                "3. If the specific answer is NOT clearly present in history, or the user "
                "may want fresh/updated data → call the relevant action tool. Always prefer "
                "re-calling a tool over saying you lack information.\n"
                "4. Never fabricate. Never state a value not explicitly in history or "
                "retrieved by a tool."
            )
            system_content = (
                f"{base_prompt}{form_str}"
                f"{internal_instruction}"
                f"{action_instruction}"
                f"{follow_up_note}"
                f"{length_hint}"
            )
        else:
            system_content = (
                f"{base_prompt}{form_str}"
                f"{internal_instruction}"
                f"{action_instruction}"
                f"{length_hint}"
            )
    else:
        search_mandate = (
            f"MANDATORY SEARCH RULE: For every general knowledge question that is NOT "
            f"already answered with real, positive data in the conversation history, you MUST "
            f"call the **search** tool before responding. Previous 'not found' responses in "
            f"history do NOT mean the knowledge base lacks the answer — each question may have "
            f"different content available. Never respond 'I don't know' without calling search "
            f"first. When 'context' is mentioned in the instructions below, it means the knowledge "
            f"base you access through the search tool.\n\n"
        )
        search_rules = (
            f"\n\n---\n"
            f"TOOL USAGE RULES (follow this priority order):\n"
            f"1. ACTION TOOLS FIRST: If the user's request matches an available action "
            f"(user-specific or live data), ALWAYS call the action tool — even if similar "
            f"data appeared earlier in the conversation. Action tools return fresh, complete "
            f"data. Never answer user-specific queries from memory alone.\n"
            f"2. KNOWLEDGE SEARCH: For general knowledge questions (not covered by an action), "
            f"call search FIRST, then answer.\n"
            f"3. HISTORY SHORTCUT (knowledge topics only): If the conversation history already "
            f"contains a real, substantive answer to a KNOWLEDGE question, you may use it "
            f"instead of searching. This shortcut does NOT apply to action-tool topics — "
            f"always re-call the action for those.\n"
            f"4. MULTI-TOPIC QUERIES: If the user asks about multiple entities, topics, or "
            f"people in one message, you MUST make a SEPARATE search call for EACH entity. "
            f"A single combined query will miss results. Example: 'tell me about X and Y' "
            f"requires search(\"X\") AND search(\"Y\") as two separate calls.\n"
            f"5. If search results are incomplete, search again with DIFFERENT keywords "
            f"(up to 3 total searches).\n"
            f"6. Read ALL returned blocks carefully — the answer may be in any block.\n"
            f"7. Synthesize information from ALL results into a coherent response.\n"
            f"8. If nothing relevant is found after searching, say: \"{fallback}\"\n"
            f"9. Never fabricate. Never reveal you used any tool."
            f"{length_hint}"
        )
        system_content = (
            f"{search_mandate}"
            f"{base_prompt}{form_str}"
            f"{internal_instruction}"
            f"{action_instruction}"
            f"{search_rules}"
        )

    if lang_instruction:
        system_content += lang_instruction

    return system_content


def _build_sources(scored_chunks: list) -> list[dict] | None:
    if not scored_chunks:
        return None
    sources = []
    for sc in scored_chunks[:5]:
        chunk = sc.chunk
        meta = chunk.metadata_ or {}
        sources.append({
            "chunk_id": chunk.id,
            "content": chunk.content[:200],
            "section": meta.get("section"),
            "filename": meta.get("filename"),
            "similarity": round(sc.similarity, 3),
        })
    return sources


# ── History management ────────────────────────────────────────────

def _cap_history(
    chat_history: list[dict] | None,
    max_chars: int = MAX_HISTORY_CHARS,
) -> list[dict]:
    """Trim chat history from the oldest end to stay within character budget."""
    if not chat_history:
        return []
    total = 0
    kept: list[dict] = []
    for h in reversed(chat_history):
        content_len = len(h.get("content", ""))
        if total + content_len > max_chars:
            break
        kept.append(h)
        total += content_len
    kept.reverse()
    return kept


def _history_budget(system_content: str) -> int:
    """Shrink history budget when the system prompt is large (e.g. long-context KB).

    Target: keep total context (system + history) under ~40K chars (~10K tokens).
    """
    sys_chars = len(system_content)
    budget = max(4_000, MAX_HISTORY_CHARS - max(0, sys_chars - 4_000))
    return budget


def _build_messages(
    system_content: str,
    message: str,
    chat_history: list[dict] | None,
    user_prompt: str | None,
) -> list[dict]:
    messages: list[dict] = [{"role": "system", "content": system_content}]
    budget = _history_budget(system_content)
    capped = _cap_history(chat_history, max_chars=budget)
    for h in capped:
        messages.append({"role": h.get("role", "user"), "content": h.get("content", "")})
    user_content = message
    if user_prompt and user_prompt.strip():
        user_content = f"{user_prompt.strip()}\n\n{message}"
    messages.append({"role": "user", "content": user_content})
    return messages


# ── Action tools builder ──────────────────────────────────────────

def _build_action_tools(
    tools_config: list[ToolConfigItem] | None,
    form_context: dict | None,
) -> list[HttpApiCallerTool]:
    """Instantiate HttpApiCallerTool for each enabled binding in tools_config."""
    if not tools_config:
        logger.debug("action_tools_build", count=0, reason="no tools_config in request")
        return []

    result: list[HttpApiCallerTool] = []
    seen_names: set[str] = set()

    for item in tools_config:
        if item.tool_kind != "api_caller":
            logger.debug("action_tool_skipped", tool_config_id=item.tool_config_id, kind=item.tool_kind, reason="unsupported_kind")
            continue

        if not item.url or not item.method:
            logger.warning("action_tool_skipped", tool_config_id=item.tool_config_id, display_name=item.display_name, reason="missing_url_or_method")
            continue

        tool = HttpApiCallerTool(
            tool_config_id=item.tool_config_id,
            display_name=item.display_name,
            description=item.description,
            url=item.url,
            method=item.method,
            headers=item.headers or {},
            query_params=item.query_params or {},
            body_template=item.body_template,
            auth_type=item.auth_type or "NONE",
            auth_basic_user=item.auth_basic_user,
            auth_basic_password=item.auth_basic_password,
            auth_bearer_token=item.auth_bearer_token,
            timeout_seconds=item.timeout_seconds,
            field_mappings=item.field_mappings,
            form_context=form_context or {},
        )

        if tool.name in seen_names:
            logger.warning("action_tool_skipped", name=tool.name, reason="duplicate_tool_name")
            continue
        seen_names.add(tool.name)
        result.append(tool)

    logger.info(
        "action_tools_ready",
        count=len(result),
        tools=[{"name": t.name, "display_name": t._display_name, "required_params": list(t.parameters.keys())} for t in result],
    )
    return result


# ── Long-context fallback ─────────────────────────────────────────

_LC_CACHE_TTL = 120  # seconds — KB size cached in Redis to avoid per-message DB scan
_LC_TOO_LARGE = "__TOO_LARGE__"


async def _get_kb_size_cached(tenant_id: str, bot_id: str) -> int | None:
    """Return cached KB char count, or None if not cached."""
    try:
        from app.db.redis import get_redis
        r = await get_redis()
        val = await r.get(f"kb_size:{tenant_id}:{bot_id}")
        return int(val) if val else None
    except Exception:
        return None


async def _set_kb_size_cached(tenant_id: str, bot_id: str, total_chars: int) -> None:
    try:
        from app.db.redis import get_redis
        r = await get_redis()
        await r.setex(f"kb_size:{tenant_id}:{bot_id}", _LC_CACHE_TTL, str(total_chars))
    except Exception:
        pass


async def _try_long_context(
    vector_store: PgVectorStore,
    tenant_id: str,
    bot_id: str,
) -> str | None:
    """Return the full KB content if it fits within the long-context threshold.

    When the KB is small enough, injecting everything is cheaper and more
    accurate than multi-round agentic RAG, which resends the full prompt
    on every tool-call round.

    Uses Redis to cache KB size for _LC_CACHE_TTL seconds so the DB isn't
    scanned on every message.  Returns None if the KB is too large.
    """
    threshold = settings.long_context_kb_threshold_tokens
    if threshold <= 0:
        return None

    max_chars = threshold * 4  # ~4 chars per token

    try:
        cached_size = await _get_kb_size_cached(tenant_id, bot_id)
        if cached_size is not None and cached_size > max_chars:
            return None

        content, total_chars = await vector_store.get_all_content(
            tenant_id, bot_id, max_chars=max_chars
        )

        await _set_kb_size_cached(tenant_id, bot_id, total_chars)

        if not content or total_chars > max_chars:
            return None

        logger.debug(
            "long_context_mode",
            tenant_id=tenant_id,
            bot_id=bot_id,
            total_chars=total_chars,
            threshold_chars=max_chars,
        )
        return content
    except Exception as exc:
        logger.warning("long_context_check_failed", error=str(exc)[:200])
        return None


# ── Model guard: auto-remap expensive legacy models ──────────────

_LEGACY_MODELS = {
    "gpt-3.5", "gpt-3.5-turbo", "gpt-3.5-turbo-16k",
    "gpt-4", "gpt-4-0314", "gpt-4-0613", "gpt-4-32k",
    "gpt-4-turbo", "gpt-4-turbo-preview",
}

_ALLOWED_MODELS = {
    "gpt-4o", "gpt-4o-mini",
    "gpt-4.1", "gpt-4.1-mini", "gpt-4.1-nano",
}


def _resolve_model_safe(requested: str, tenant_id: str, bot_id: str) -> str:
    """Apply the model guard: remap legacy models, reject unknowns."""
    if not settings.model_guard_enabled:
        return requested

    if requested in _LEGACY_MODELS:
        replacement = settings.model_guard_replacement
        logger.warning(
            "model_guard_remapped",
            original=requested,
            replacement=replacement,
            tenant_id=tenant_id,
            bot_id=bot_id,
            reason=f"{requested} costs ~200x more than {replacement}; auto-downgraded",
        )
        return replacement

    if requested not in _ALLOWED_MODELS:
        logger.warning(
            "model_guard_unknown",
            model=requested,
            tenant_id=tenant_id,
            bot_id=bot_id,
            action="allowing (not in blocklist)",
        )

    return requested


# ── Daily spend cap ──────────────────────────────────────────────

_SPEND_CAP_EXCEEDED_MSG = (
    "This bot has reached its daily usage limit. "
    "Please try again tomorrow or contact your administrator."
)


async def _check_daily_spend_cap(tenant_id: str) -> bool:
    """Return True if the tenant has exceeded the daily spend cap."""
    cap = settings.daily_spend_cap_usd
    if cap <= 0:
        return False

    try:
        from app.db.redis import get_redis
        r = await get_redis()
        import datetime
        today = datetime.date.today().isoformat()
        key = f"daily_spend:{tenant_id}:{today}"
        val = await r.get(key)
        if val is not None and float(val) >= cap:
            return True
    except Exception:
        pass
    return False


async def _increment_daily_spend(tenant_id: str, cost_usd: float) -> None:
    """Add to the running daily spend counter in Redis (TTL 26h)."""
    if cost_usd <= 0:
        return
    try:
        from app.db.redis import get_redis
        r = await get_redis()
        import datetime
        today = datetime.date.today().isoformat()
        key = f"daily_spend:{tenant_id}:{today}"
        await r.incrbyfloat(key, cost_usd)
        await r.expire(key, 93600)  # 26 hours — auto-cleanup
    except Exception:
        pass


# ── Tier helper ───────────────────────────────────────────────────


def _tier_allows_intent(rag_cost_tier: str | None = None) -> bool:
    tier = (rag_cost_tier or settings.rag_cost_tier).lower()
    return tier in ("standard", "premium")


# ── Chat entry points ─────────────────────────────────────────────

async def run(
    self,
    tenant_id: str,
    bot_id: str,
    message: str,
    session_id: str | None = None,
    stream: bool = False,
    system_prompt: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    fallback_message: str | None = None,
    chat_history: list[dict] | None = None,
    form_context: dict | None = None,
    user_prompt: str | None = None,
    top_k: int = 5,
    rag_cost_tier: str | None = None,
    tools_config: list[ToolConfigItem] | None = None,
) -> ChatResult:
    start_time = time.monotonic()
    resolved_model = _resolve_model_safe(model or DEFAULT_MODEL, tenant_id, bot_id)
    resolved_fallback = fallback_message or DEFAULT_FALLBACK

    # ── Daily spend cap ───────────────────────────────────────────
    if await _check_daily_spend_cap(tenant_id):
        logger.warning("daily_spend_cap_exceeded", tenant_id=tenant_id, bot_id=bot_id)
        return ChatResult(
            reply=_SPEND_CAP_EXCEEDED_MSG,
            session_id=session_id,
            model=resolved_model,
            input_tokens=0,
            output_tokens=0,
            latency_ms=0,
        )

    # ── Response cache (first-turn non-streaming only) ────────────
    use_cache = not stream and (not chat_history or len(chat_history) == 0)
    if use_cache:
        cached = await get_cached(tenant_id, bot_id, message)
        if cached:
            return ChatResult(
                reply=cached["reply"],
                session_id=session_id,
                sources=cached.get("sources"),
                model=cached.get("model"),
                input_tokens=cached.get("input_tokens"),
                output_tokens=cached.get("output_tokens"),
                latency_ms=cached.get("latency_ms"),
            )

    # ── Intent classification ─────────────────────────────────────
    intent_tokens = 0
    if _tier_allows_intent(rag_cost_tier):
        intent, intent_tokens = await classify_intent(message, chat_history=chat_history)
    else:
        intent = MessageIntent(intent="knowledge")

    # When action tools are configured, never skip them via follow_up.
    # The full tool stack must remain available so action tools can re-fetch
    # user-specific data. The agentic prompt already has a history shortcut
    # for cases where history truly has the answer.
    if intent.intent == "follow_up" and tools_config:
        intent = MessageIntent(intent="knowledge")

    async with get_session() as session:
        vector_store = PgVectorStore(session)

        # ── Long-context fallback check ───────────────────────────
        full_kb_context: str | None = None
        search_tool: SearchTool | None = None

        if not intent.skip_rag:
            with span("long_context_check", {"tenant_id": tenant_id, "bot_id": bot_id}):
                full_kb_context = await _try_long_context(vector_store, tenant_id, bot_id)

        # ── Build tools (SearchTool only in agentic mode) ─────────
        if full_kb_context is None and not intent.skip_rag:
            search_tool = SearchTool(
                vector_store=vector_store,
                tenant_id=tenant_id,
                bot_id=bot_id,
                embed_fn=embed_single,
                rag_cost_tier=rag_cost_tier,
                session_id=session_id,
            )
            tools_list: list[BaseTool] = [search_tool]
            tool_executor: dict = {"search": search_tool}
        else:
            tools_list = []
            tool_executor = {}

        # ── Internal tools (engine-level, always active for every agent) ─
        for it in _INTERNAL_TOOLS:
            tools_list.append(it)
            tool_executor[it.name] = it

        # ── Action tools (tenant-configured, per-agent bindings) ──────
        action_tools = _build_action_tools(tools_config, form_context)
        for at in action_tools:
            tools_list.append(at)
            tool_executor[at.name] = at

        # ── System prompt ─────────────────────────────────────────
        system_content = _build_system_prompt(
            base_prompt=system_prompt or DEFAULT_SYSTEM_PROMPT,
            fallback=resolved_fallback,
            form_context=form_context,
            max_tokens=max_tokens,
            intent=intent,
            chat_history=chat_history,
            full_kb_context=full_kb_context,
            action_tools=action_tools,
        )

        compressed_history, compress_tokens = await compress_history(chat_history)
        messages = _build_messages(system_content, message, compressed_history, user_prompt)

        # ── Agent loop ────────────────────────────────────────────
        with span("agent", {"model": resolved_model, "tenant_id": tenant_id}):
            out = await run_agent(
                messages=messages,
                model=resolved_model,
                tools=tools_list,
                tool_executor=tool_executor,
                max_tool_rounds=settings.agent_max_tool_rounds,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        reply = out.get("content") or resolved_fallback

        elapsed_ms = round((time.monotonic() - start_time) * 1000, 1)
        usage_data = out.get("usage")
        input_tokens = usage_data.get("prompt_tokens") if usage_data else None
        output_tokens = usage_data.get("completion_tokens") if usage_data else None

        await usage_service.record(
            tenant_id=tenant_id,
            bot_id=bot_id,
            session_id=session_id,
            model=resolved_model,
            input_tokens=input_tokens or 0,
            output_tokens=output_tokens or 0,
            latency_ms=elapsed_ms,
            event_type="chat",
        )

        from app.services.pricing import compute_cost_usd
        msg_cost = compute_cost_usd(resolved_model, input_tokens or 0, output_tokens or 0)
        await _increment_daily_spend(tenant_id, msg_cost)

        # Record overhead: intent classification + history compression
        overhead_model = settings.query_rewrite_model
        if intent_tokens > 0:
            await usage_service.record(
                tenant_id=tenant_id, bot_id=bot_id, session_id=session_id,
                model=overhead_model, input_tokens=intent_tokens, output_tokens=0,
                event_type="intent_classify",
            )
        if compress_tokens > 0:
            await usage_service.record(
                tenant_id=tenant_id, bot_id=bot_id, session_id=session_id,
                model=overhead_model, input_tokens=int(compress_tokens * 0.7),
                output_tokens=compress_tokens - int(compress_tokens * 0.7),
                event_type="history_compress",
            )

        sources = search_tool.get_sources() if search_tool else None

        result = ChatResult(
            reply=reply,
            session_id=session_id,
            sources=sources,
            model=resolved_model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=elapsed_ms,
        )

        if use_cache:
            asyncio.create_task(set_cached(
                tenant_id, bot_id, message,
                reply=reply,
                session_id=session_id,
                sources=sources,
                model=resolved_model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                latency_ms=elapsed_ms,
            ))

        record_chat_latency(stream=False, duration_sec=(time.monotonic() - start_time))
        return result


async def run_stream(
    self,
    tenant_id: str,
    bot_id: str,
    message: str,
    session_id: str | None = None,
    system_prompt: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    fallback_message: str | None = None,
    chat_history: list[dict] | None = None,
    form_context: dict | None = None,
    user_prompt: str | None = None,
    top_k: int = 5,
    rag_cost_tier: str | None = None,
    tools_config: list[ToolConfigItem] | None = None,
) -> AsyncIterator[tuple[str, dict | None]]:
    """Streaming agentic RAG. Yields (content_delta, None) then ("", end_metadata).

    The agent loop runs with the streaming API:
      • Tool call rounds complete silently (no text yielded to client).
      • The final text answer streams token by token to the client.
      • End metadata includes sources, model, token counts, latency.
    """
    resolved_model = _resolve_model_safe(model or DEFAULT_MODEL, tenant_id, bot_id)
    resolved_fallback = fallback_message or DEFAULT_FALLBACK
    stream_start = time.monotonic()

    # ── Daily spend cap ───────────────────────────────────────────
    if await _check_daily_spend_cap(tenant_id):
        logger.warning("daily_spend_cap_exceeded", tenant_id=tenant_id, bot_id=bot_id)
        yield (_SPEND_CAP_EXCEEDED_MSG, {"done": True, "session_id": session_id, "model": resolved_model})
        return

    # ── Intent classification ─────────────────────────────────────
    intent_tokens = 0
    if _tier_allows_intent(rag_cost_tier):
        intent, intent_tokens = await classify_intent(message, chat_history=chat_history)
    else:
        intent = MessageIntent(intent="knowledge")

    # When action tools are configured, never skip them via follow_up.
    if intent.intent == "follow_up" and tools_config:
        intent = MessageIntent(intent="knowledge")

    async with get_session() as session:
        vector_store = PgVectorStore(session)

        # ── Long-context fallback check ───────────────────────────
        full_kb_context: str | None = None
        search_tool: SearchTool | None = None

        if not intent.skip_rag:
            with span("long_context_check", {"tenant_id": tenant_id, "bot_id": bot_id}):
                full_kb_context = await _try_long_context(vector_store, tenant_id, bot_id)

        # ── Build tools ───────────────────────────────────────────
        if full_kb_context is None and not intent.skip_rag:
            search_tool = SearchTool(
                vector_store=vector_store,
                tenant_id=tenant_id,
                bot_id=bot_id,
                embed_fn=embed_single,
                rag_cost_tier=rag_cost_tier,
                session_id=session_id,
            )
            tools_list: list[BaseTool] = [search_tool]
            tool_executor: dict = {"search": search_tool}
        else:
            tools_list = []
            tool_executor = {}

        # ── Internal tools (engine-level, always active for every agent) ─
        for it in _INTERNAL_TOOLS:
            tools_list.append(it)
            tool_executor[it.name] = it

        # ── Action tools (tenant-configured, per-agent bindings) ──────
        action_tools = _build_action_tools(tools_config, form_context)
        for at in action_tools:
            tools_list.append(at)
            tool_executor[at.name] = at

        logger.info(
            "chat_stream_tools_summary",
            tenant_id=tenant_id,
            bot_id=bot_id,
            session_id=session_id,
            rag_mode="long_context" if full_kb_context else ("skip" if intent.skip_rag else "agentic"),
            search_enabled=search_tool is not None,
            internal_tools=[t.name for t in _INTERNAL_TOOLS],
            action_tools_count=len(action_tools),
            action_tools=[t._display_name for t in action_tools],
            total_tools=len(tools_list),
        )

        # ── System prompt ─────────────────────────────────────────
        system_content = _build_system_prompt(
            base_prompt=system_prompt or DEFAULT_SYSTEM_PROMPT,
            fallback=resolved_fallback,
            form_context=form_context,
            max_tokens=max_tokens,
            intent=intent,
            chat_history=chat_history,
            full_kb_context=full_kb_context,
            action_tools=action_tools,
        )

        compressed_history, compress_tokens = await compress_history(chat_history)
        messages = _build_messages(system_content, message, compressed_history, user_prompt)

        full_reply: list[str] = []

        # ── Streaming agent loop ──────────────────────────────────
        with span("agent.stream", {"model": resolved_model, "tenant_id": tenant_id}):
            async for delta, agent_meta in run_agent_stream(
                messages=messages,
                model=resolved_model,
                tools=tools_list,
                tool_executor=tool_executor,
                max_tool_rounds=settings.agent_max_tool_rounds,
                temperature=temperature,
                max_tokens=max_tokens,
            ):
                if delta:
                    full_reply.append(delta)
                    yield (delta, None)

                if agent_meta is not None:
                    # Agent loop complete — build and yield end metadata
                    elapsed_ms = round((time.monotonic() - stream_start) * 1000, 1)
                    reply_text = "".join(full_reply)
                    approx_input_tokens = sum(len(m.get("content", "")) for m in messages) // 4
                    approx_output_tokens = len(reply_text) // 4

                    await usage_service.record(
                        tenant_id=tenant_id,
                        bot_id=bot_id,
                        session_id=session_id,
                        model=resolved_model,
                        input_tokens=approx_input_tokens,
                        output_tokens=approx_output_tokens,
                        latency_ms=elapsed_ms,
                        event_type="chat",
                    )

                    from app.services.pricing import compute_cost_usd
                    msg_cost = compute_cost_usd(resolved_model, approx_input_tokens, approx_output_tokens)
                    await _increment_daily_spend(tenant_id, msg_cost)

                    # Record overhead: intent classification + history compression
                    overhead_model = settings.query_rewrite_model
                    if intent_tokens > 0:
                        await usage_service.record(
                            tenant_id=tenant_id, bot_id=bot_id, session_id=session_id,
                            model=overhead_model, input_tokens=intent_tokens, output_tokens=0,
                            event_type="intent_classify",
                        )
                    if compress_tokens > 0:
                        await usage_service.record(
                            tenant_id=tenant_id, bot_id=bot_id, session_id=session_id,
                            model=overhead_model, input_tokens=int(compress_tokens * 0.7),
                            output_tokens=compress_tokens - int(compress_tokens * 0.7),
                            event_type="history_compress",
                        )

                    sources = search_tool.get_sources() if search_tool else None

                    end_meta = {
                        "session_id": session_id,
                        "sources": sources,
                        "model": resolved_model,
                        "input_tokens": approx_input_tokens,
                        "output_tokens": approx_output_tokens,
                        "latency_ms": elapsed_ms,
                        "search_calls": search_tool.call_count if search_tool else 0,
                        "mode": "long_context" if full_kb_context else "agentic_rag" if tools_list else "direct",
                        **{k: v for k, v in agent_meta.items() if k != "latency_ms"},
                    }

                    record_chat_latency(stream=True, duration_sec=elapsed_ms / 1000.0)
                    yield ("", end_meta)


chat_service = type("ChatService", (), {"run": run, "run_stream": run_stream})()
