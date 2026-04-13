"""Base tool interface (name, description, params)."""

from abc import ABC, abstractmethod
from typing import Any


class BaseTool(ABC):
    name: str
    description: str
    parameters: dict[str, Any] | None = None

    @abstractmethod
    async def run(self, **kwargs: Any) -> Any:
        pass

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {"type": "object", "properties": self.parameters or {}, "required": list((self.parameters or {}).keys())},
            },
        }

    def to_anthropic_schema(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": {"type": "object", "properties": self.parameters or {}, "required": list((self.parameters or {}).keys())},
        }
