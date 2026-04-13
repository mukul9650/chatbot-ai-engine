"""GET /tools (dynamic tool registry per bot)."""

from fastapi import APIRouter, Depends

from app.core.security import require_internal_jwt
from app.core.tenant import TenantContext
from app.schemas.tools import ToolDefinition
from app.llm.tools.registry import tool_registry

router = APIRouter()


@router.get("", response_model=list[ToolDefinition])
async def list_tools(ctx: TenantContext = Depends(require_internal_jwt)):
    tools_list = await tool_registry.get_tools_for_bot(tenant_id=ctx.tenant_id, bot_id=ctx.bot_id)
    return [ToolDefinition(name=t.name, description=t.description, parameters=t.parameters) for t in tools_list]
