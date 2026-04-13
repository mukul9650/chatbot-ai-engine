"""ToolDefinition, ToolExecutionResult."""

from pydantic import BaseModel
from typing import Any


class ToolDefinition(BaseModel):
    name: str
    description: str
    parameters: dict[str, Any] | None = None


class ToolExecutionResult(BaseModel):
    tool_name: str
    result: Any
