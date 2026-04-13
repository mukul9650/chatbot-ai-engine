"""Tenant context resolution (from token/header)."""

from dataclasses import dataclass


@dataclass
class TenantContext:
    tenant_id: str
    bot_id: str
    source_id: str | None = None


async def get_tenant_context() -> TenantContext:
    """Dependency that returns tenant context; use with require_internal_or_embed."""
    # Actual resolution is in auth.require_internal_or_embed; this is for type hints.
    raise NotImplementedError("Use require_internal_or_embed dependency")
