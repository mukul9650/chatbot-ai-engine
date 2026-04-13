"""Permission checks for tenant-scoped resources (future: RBAC, bot-level)."""

from app.core.tenant import TenantContext


def can_access_bot(ctx: TenantContext, bot_id: str) -> bool:
    """True if the tenant context is allowed to access the given bot."""
    return ctx.bot_id == bot_id


def can_access_tenant(ctx: TenantContext, tenant_id: str) -> bool:
    """True if the context belongs to the given tenant."""
    return ctx.tenant_id == tenant_id
