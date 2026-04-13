"""POST /chat, POST /chat/stream, GET /chat/sessions."""

import json
from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from app.core.rate_limit import require_chat_rate_limit
from app.core.tenant import TenantContext
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.chat import chat_service

router = APIRouter()


@router.post("", response_model=ChatResponse)
async def chat(
    body: ChatRequest,
    ctx: TenantContext = Depends(require_chat_rate_limit),
):
    history_dicts = [h.model_dump() for h in body.chat_history] if body.chat_history else None
    result = await chat_service.run(
        tenant_id=ctx.tenant_id,
        bot_id=ctx.bot_id,
        message=body.message,
        session_id=body.session_id,
        stream=body.stream,
        system_prompt=body.system_prompt,
        user_prompt=body.user_prompt,
        model=body.model,
        temperature=body.temperature,
        max_tokens=body.max_tokens,
        fallback_message=body.fallback_message,
        chat_history=history_dicts,
        form_context=body.form_context,
        top_k=body.top_k,
        rag_cost_tier=body.rag_cost_tier,
        tools_config=body.tools_config,
    )
    return ChatResponse(
        reply=result.reply,
        session_id=result.session_id,
        sources=result.sources,
        model=result.model,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        latency_ms=result.latency_ms,
    )


async def _stream_generator(body: ChatRequest, ctx: TenantContext):
    history_dicts = [h.model_dump() for h in body.chat_history] if body.chat_history else None
    async for content_delta, end_meta in chat_service.run_stream(
        tenant_id=ctx.tenant_id,
        bot_id=ctx.bot_id,
        message=body.message,
        session_id=body.session_id,
        system_prompt=body.system_prompt,
        user_prompt=body.user_prompt,
        model=body.model,
        temperature=body.temperature,
        max_tokens=body.max_tokens,
        fallback_message=body.fallback_message,
        chat_history=history_dicts,
        form_context=body.form_context,
        top_k=body.top_k,
        rag_cost_tier=body.rag_cost_tier,
        tools_config=body.tools_config,
    ):
        if content_delta:
            yield f"data: {json.dumps({'content': content_delta})}\n\n"
        if end_meta:
            yield f"data: {json.dumps({'done': True, **end_meta})}\n\n"


@router.post("/stream")
async def chat_stream(
    body: ChatRequest,
    ctx: TenantContext = Depends(require_chat_rate_limit),
):
    """Stream LLM reply as SSE. Each event: data: {\"content\": \"...\"} or data: {\"done\": true, \"session_id\", \"sources\", \"model\"}."""
    return StreamingResponse(
        _stream_generator(body, ctx),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
