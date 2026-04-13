"""IngestRequest, IngestBatchRequest, IngestStatusResponse."""

from pydantic import BaseModel, Field


class IngestRequest(BaseModel):
    tenant_id: str | None = None  # Optional when provided via ingest JWT
    bot_id: str | None = None
    source_id: str = Field(..., description="Required in body")
    source_type: str = Field(..., description="file | url | text")
    file_url: str | None = None
    content: str | None = None
    file_fetch_token: str | None = Field(None, description="JWT for Python to fetch file from Node")


class IngestResponse(BaseModel):
    status: str = Field(..., description="ready | accepted")
    job_id: str | None = None
    message: str | None = None


# --- Batch ingest (production: 1 API call for N items, tenant-scoped) ---


class IngestBatchItem(BaseModel):
    """Single item in a batch ingest request."""

    source_id: str = Field(..., description="Knowledge source ID")
    source_type: str = Field(..., description="file | url | text")
    file_url: str | None = None
    content: str | None = None
    file_fetch_token: str | None = Field(None, description="JWT for Python to fetch file from Node (file type only)")


class IngestBatchRequest(BaseModel):
    """Batch ingest: N items in one request. Tenant/bot from JWT."""

    items: list[IngestBatchItem] = Field(..., min_length=1, max_length=100)


class IngestBatchItemResult(BaseModel):
    source_id: str
    status: str = Field(..., description="ready | accepted")
    job_id: str | None = None
    message: str | None = None


class IngestBatchResponse(BaseModel):
    """One result per item; accepted = count of items accepted for processing."""

    accepted: int = Field(..., description="Number of items accepted")
    results: list[IngestBatchItemResult] = Field(default_factory=list)


class IngestStatusResponse(BaseModel):
    job_id: str
    source_id: str
    status: str = Field(..., description="pending | processing | ready | failed")
    error_message: str | None = None
