"""TenantContext, Pagination."""

from pydantic import BaseModel


class TenantContextSchema(BaseModel):
    tenant_id: str
    bot_id: str
    source_id: str | None = None


class PaginationParams(BaseModel):
    limit: int = 20
    offset: int = 0


class PaginatedResponse(BaseModel):
    total: int
    limit: int
    offset: int
