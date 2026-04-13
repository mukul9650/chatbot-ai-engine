"""Ingestion job status."""

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models.ingestion_job import IngestionJob


class IngestionJobRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def create(self, tenant_id: str, bot_id: str, source_id: str, celery_task_id: str | None = None) -> IngestionJob:
        job = IngestionJob(
            tenant_id=tenant_id,
            bot_id=bot_id,
            source_id=source_id,
            status="pending" if celery_task_id else "processing",
            celery_task_id=celery_task_id,
        )
        self.session.add(job)
        await self.session.flush()
        return job

    async def get_by_source(self, tenant_id: str, bot_id: str, source_id: str) -> IngestionJob | None:
        stmt = select(IngestionJob).where(
            IngestionJob.tenant_id == tenant_id,
            IngestionJob.bot_id == bot_id,
            IngestionJob.source_id == source_id,
        ).order_by(IngestionJob.created_at.desc()).limit(1)
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def update_status(self, job_id: str, status: str, error_message: str | None = None) -> None:
        job = await self.session.get(IngestionJob, job_id)
        if job:
            job.status = status
            job.error_message = error_message
            await self.session.flush()

    async def list_by_tenant_bot(self, tenant_id: str, bot_id: str, source_id: str | None = None) -> list[IngestionJob]:
        stmt = select(IngestionJob).where(
            IngestionJob.tenant_id == tenant_id,
            IngestionJob.bot_id == bot_id,
        )
        if source_id:
            stmt = stmt.where(IngestionJob.source_id == source_id)
        stmt = stmt.order_by(IngestionJob.created_at.desc())
        result = await self.session.execute(stmt)
        return list(result.scalars().all())
