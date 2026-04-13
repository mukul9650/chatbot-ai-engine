"""Placeholder for tenant-defined tools."""

from typing import Any

from app.llm.tools.base import BaseTool


class CustomTool(BaseTool):
    name = "custom"
    description = "Custom tool placeholder; configure per bot."
    parameters = {"input": {"type": "string", "description": "Input"}}

    async def run(self, input: str = "", **kwargs: Any) -> Any:
        return "Custom tool not configured."
