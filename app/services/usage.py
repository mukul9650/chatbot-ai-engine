"""Record usage, aggregate (tokens, cost)."""

from app.db.session import get_session
from app.db.repositories.usage_repo import UsageRepository
from app.services.pricing import compute_cost_usd
from app.observability.logging import get_logger

logger = get_logger(__name__)


async def record(
    tenant_id: str,
    bot_id: str,
    session_id: str | None,
    model: str,
    input_tokens: int,
    output_tokens: int,
    latency_ms: float | None = None,
    event_type: str = "chat",
    source_id: str | None = None,
) -> None:
    cost_usd = compute_cost_usd(model, input_tokens, output_tokens)
    try:
        async with get_session() as session:
            repo = UsageRepository(session)
            await repo.record(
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
    except Exception as exc:
        logger.warning("usage_record_failed", error=str(exc), event_type=event_type)
