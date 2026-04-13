"""Usage events for billing and analytics."""

from datetime import datetime

from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models.usage_event import UsageEvent


class UsageRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def record(
        self,
        tenant_id: str,
        bot_id: str,
        session_id: str | None,
        model: str,
        input_tokens: int,
        output_tokens: int,
        latency_ms: float | None = None,
        event_type: str = "chat",
        cost_usd: float | None = None,
        source_id: str | None = None,
    ) -> UsageEvent:
        event = UsageEvent(
            tenant_id=tenant_id,
            bot_id=bot_id,
            session_id=session_id,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            event_type=event_type,
            cost_usd=cost_usd,
            source_id=source_id,
        )
        self.session.add(event)
        await self.session.flush()
        return event

    async def aggregate_by_tenant(self, tenant_id: str, limit: int = 100) -> list[dict]:
        stmt = (
            select(
                UsageEvent.bot_id,
                UsageEvent.model,
                func.sum(UsageEvent.input_tokens).label("input_tokens"),
                func.sum(UsageEvent.output_tokens).label("output_tokens"),
            )
            .where(UsageEvent.tenant_id == tenant_id)
            .group_by(UsageEvent.bot_id, UsageEvent.model)
            .limit(limit)
        )
        result = await self.session.execute(stmt)
        return [row._mapping for row in result.all()]

    async def aggregate_cost(
        self,
        tenant_id: str,
        bot_id: str | None = None,
        event_type: str | None = None,
        start_date: datetime | None = None,
        end_date: datetime | None = None,
    ) -> list[dict]:
        """Aggregate tokens and cost grouped by event_type and model."""
        stmt = select(
            UsageEvent.event_type,
            UsageEvent.model,
            func.sum(UsageEvent.input_tokens).label("input_tokens"),
            func.sum(UsageEvent.output_tokens).label("output_tokens"),
            func.sum(UsageEvent.cost_usd).label("cost_usd"),
            func.count().label("call_count"),
        ).where(UsageEvent.tenant_id == tenant_id)

        if bot_id:
            stmt = stmt.where(UsageEvent.bot_id == bot_id)
        if event_type:
            stmt = stmt.where(UsageEvent.event_type == event_type)
        if start_date:
            stmt = stmt.where(UsageEvent.created_at >= start_date)
        if end_date:
            stmt = stmt.where(UsageEvent.created_at <= end_date)

        stmt = stmt.group_by(UsageEvent.event_type, UsageEvent.model)
        result = await self.session.execute(stmt)
        return [dict(row._mapping) for row in result.all()]

    async def aggregate_by_bot(
        self,
        tenant_id: str,
        start_date: datetime | None = None,
        end_date: datetime | None = None,
    ) -> list[dict]:
        """Aggregate tokens and cost grouped by bot_id."""
        stmt = select(
            UsageEvent.bot_id,
            func.sum(UsageEvent.input_tokens).label("input_tokens"),
            func.sum(UsageEvent.output_tokens).label("output_tokens"),
            func.sum(UsageEvent.cost_usd).label("cost_usd"),
            func.count().label("call_count"),
        ).where(UsageEvent.tenant_id == tenant_id)

        if start_date:
            stmt = stmt.where(UsageEvent.created_at >= start_date)
        if end_date:
            stmt = stmt.where(UsageEvent.created_at <= end_date)

        stmt = stmt.group_by(UsageEvent.bot_id)
        result = await self.session.execute(stmt)
        return [dict(row._mapping) for row in result.all()]
