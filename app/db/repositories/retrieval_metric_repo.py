"""Retrieval metrics repository — records and queries per-query retrieval performance."""

from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models.retrieval_metric import RetrievalMetric


class RetrievalMetricRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def record(self, **kwargs) -> RetrievalMetric:
        metric = RetrievalMetric(**kwargs)
        self.session.add(metric)
        await self.session.flush()
        return metric

    async def get_summary(self, tenant_id: str, bot_id: str, days: int = 7) -> dict:
        """Aggregate retrieval quality metrics over recent days."""
        stmt = (
            select(
                func.count().label("total_queries"),
                func.avg(RetrievalMetric.top_similarity).label("avg_top_similarity"),
                func.avg(RetrievalMetric.avg_similarity).label("avg_avg_similarity"),
                func.avg(RetrievalMetric.num_candidates).label("avg_candidates"),
                func.avg(RetrievalMetric.num_after_rerank).label("avg_after_rerank"),
                func.avg(RetrievalMetric.total_latency_ms).label("avg_total_latency"),
                func.count().filter(RetrievalMetric.num_candidates == 0).label("zero_result_queries"),
            )
            .where(
                RetrievalMetric.tenant_id == tenant_id,
                RetrievalMetric.bot_id == bot_id,
            )
        )
        result = await self.session.execute(stmt)
        row = result.one_or_none()
        if not row or not row.total_queries:
            return {"total_queries": 0}
        return {
            "total_queries": row.total_queries,
            "avg_top_similarity": round(float(row.avg_top_similarity or 0), 3),
            "avg_avg_similarity": round(float(row.avg_avg_similarity or 0), 3),
            "avg_candidates": round(float(row.avg_candidates or 0), 1),
            "avg_after_rerank": round(float(row.avg_after_rerank or 0), 1),
            "avg_total_latency_ms": round(float(row.avg_total_latency or 0), 1),
            "zero_result_rate": round(float(row.zero_result_queries or 0) / row.total_queries * 100, 1),
        }
