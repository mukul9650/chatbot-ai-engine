"""Feedback repository for chat quality tracking."""

from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models.feedback import ChatFeedback


class FeedbackRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def create(
        self,
        tenant_id: str,
        bot_id: str,
        rating: int,
        session_id: str | None = None,
        message_id: str | None = None,
        query: str | None = None,
        response: str | None = None,
        source_chunk_ids: list[str] | None = None,
        comment: str | None = None,
    ) -> ChatFeedback:
        feedback = ChatFeedback(
            tenant_id=tenant_id,
            bot_id=bot_id,
            session_id=session_id,
            message_id=message_id,
            rating=rating,
            query=query,
            response=response,
            source_chunk_ids=source_chunk_ids,
            comment=comment,
        )
        self.session.add(feedback)
        await self.session.flush()
        return feedback

    async def get_stats(self, tenant_id: str, bot_id: str) -> dict:
        """Get feedback stats: total, positive, negative, satisfaction rate."""
        stmt = (
            select(
                func.count().label("total"),
                func.sum(func.cast(ChatFeedback.rating > 0, type_=func.literal(1).__class__)).label("positive"),
                func.sum(func.cast(ChatFeedback.rating < 0, type_=func.literal(1).__class__)).label("negative"),
            )
            .where(
                ChatFeedback.tenant_id == tenant_id,
                ChatFeedback.bot_id == bot_id,
            )
        )
        result = await self.session.execute(stmt)
        row = result.one_or_none()
        if not row:
            return {"total": 0, "positive": 0, "negative": 0, "satisfaction_rate": 0.0}
        total = row.total or 0
        positive = row.positive or 0
        negative = row.negative or 0
        rate = (positive / total * 100) if total > 0 else 0.0
        return {
            "total": total,
            "positive": positive,
            "negative": negative,
            "satisfaction_rate": round(rate, 1),
        }

    async def get_negative_feedback(
        self, tenant_id: str, bot_id: str, limit: int = 50
    ) -> list[ChatFeedback]:
        """Get recent negative feedback for analysis."""
        stmt = (
            select(ChatFeedback)
            .where(
                ChatFeedback.tenant_id == tenant_id,
                ChatFeedback.bot_id == bot_id,
                ChatFeedback.rating < 0,
            )
            .order_by(ChatFeedback.created_at.desc())
            .limit(limit)
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())
