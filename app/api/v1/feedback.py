"""POST /feedback — record thumbs up/down, GET /feedback/stats — satisfaction metrics."""

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from app.core.tenant import TenantContext
from app.core.security.auth import require_internal_or_embed
from app.db.session import get_session
from app.db.repositories.feedback_repo import FeedbackRepository

router = APIRouter()


class FeedbackRequest(BaseModel):
    session_id: str | None = None
    message_id: str | None = None
    rating: int  # +1 or -1
    query: str | None = None
    response: str | None = None
    source_chunk_ids: list[str] | None = None
    comment: str | None = None


class FeedbackResponse(BaseModel):
    id: str
    status: str = "recorded"


class FeedbackStatsResponse(BaseModel):
    total: int
    positive: int
    negative: int
    satisfaction_rate: float


@router.post("", response_model=FeedbackResponse)
async def submit_feedback(
    body: FeedbackRequest,
    ctx: TenantContext = Depends(require_internal_or_embed),
):
    clamped_rating = max(-1, min(1, body.rating))
    async with get_session() as session:
        repo = FeedbackRepository(session)
        fb = await repo.create(
            tenant_id=ctx.tenant_id,
            bot_id=ctx.bot_id,
            rating=clamped_rating,
            session_id=body.session_id,
            message_id=body.message_id,
            query=body.query,
            response=body.response,
            source_chunk_ids=body.source_chunk_ids,
            comment=body.comment,
        )
        return FeedbackResponse(id=fb.id)


@router.get("/stats", response_model=FeedbackStatsResponse)
async def feedback_stats(
    ctx: TenantContext = Depends(require_internal_or_embed),
):
    async with get_session() as session:
        repo = FeedbackRepository(session)
        stats = await repo.get_stats(tenant_id=ctx.tenant_id, bot_id=ctx.bot_id)
        return FeedbackStatsResponse(**stats)
