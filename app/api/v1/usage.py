"""GET /usage — tenant usage breakdown by event type and bot."""

from datetime import datetime

from fastapi import APIRouter, Depends, Query

from app.core.security import require_internal_jwt
from app.core.tenant import TenantContext
from app.db.session import get_session
from app.db.repositories.usage_repo import UsageRepository

router = APIRouter()


@router.get("")
async def usage(
    ctx: TenantContext = Depends(require_internal_jwt),
    bot_id: str | None = Query(None, description="Filter by bot"),
    event_type: str | None = Query(None, description="Filter by event type"),
    start_date: datetime | None = Query(None, description="Start date (ISO 8601)"),
    end_date: datetime | None = Query(None, description="End date (ISO 8601)"),
):
    async with get_session() as session:
        repo = UsageRepository(session)

        rows = await repo.aggregate_cost(
            tenant_id=ctx.tenant_id,
            bot_id=bot_id,
            event_type=event_type,
            start_date=start_date,
            end_date=end_date,
        )

        by_event: dict[str, dict] = {}
        total_input = 0
        total_output = 0
        total_cost = 0.0
        total_calls = 0

        for row in rows:
            et = row["event_type"]
            if et not in by_event:
                by_event[et] = {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "call_count": 0}
            by_event[et]["input_tokens"] += row["input_tokens"] or 0
            by_event[et]["output_tokens"] += row["output_tokens"] or 0
            by_event[et]["cost_usd"] += row["cost_usd"] or 0.0
            by_event[et]["call_count"] += row["call_count"] or 0
            total_input += row["input_tokens"] or 0
            total_output += row["output_tokens"] or 0
            total_cost += row["cost_usd"] or 0.0
            total_calls += row["call_count"] or 0

        for v in by_event.values():
            v["cost_usd"] = round(v["cost_usd"], 6)

        bot_rows = await repo.aggregate_by_bot(
            tenant_id=ctx.tenant_id,
            start_date=start_date,
            end_date=end_date,
        )

        by_bot = [
            {
                "bot_id": r["bot_id"],
                "input_tokens": r["input_tokens"] or 0,
                "output_tokens": r["output_tokens"] or 0,
                "cost_usd": round(r["cost_usd"] or 0.0, 6),
                "call_count": r["call_count"] or 0,
            }
            for r in bot_rows
        ]

    return {
        "tenant_id": ctx.tenant_id,
        "period": {
            "start": start_date.isoformat() if start_date else None,
            "end": end_date.isoformat() if end_date else None,
        },
        "total_input_tokens": total_input,
        "total_output_tokens": total_output,
        "total_cost_usd": round(total_cost, 6),
        "total_api_calls": total_calls,
        "by_event_type": by_event,
        "by_bot": by_bot,
    }
