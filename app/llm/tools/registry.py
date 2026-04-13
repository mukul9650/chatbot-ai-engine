"""Tool registry (load from DB/config per bot)."""

from typing import TYPE_CHECKING

from app.llm.tools.base import BaseTool
from app.llm.tools.search import SearchTool

if TYPE_CHECKING:
    pass


class ToolRegistry:
    """Load and return tools for a given bot. Default: built-in tools only."""

    _builtin: list[type[BaseTool]] = [SearchTool]

    async def get_tools_for_bot(self, tenant_id: str, bot_id: str) -> list[BaseTool]:
        # TODO: load bot-specific tool config from BFF/DB; for now return built-in
        return [t() for t in self._builtin]

    def get_openai_schemas_for_bot(self, tools: list[BaseTool]) -> list[dict]:
        return [t.to_openai_schema() for t in tools]


tool_registry = ToolRegistry()
