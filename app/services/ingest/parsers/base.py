"""Parser interface."""

from abc import ABC, abstractmethod


class BaseParser(ABC):
    @abstractmethod
    async def parse(self, source: str, content: bytes | str | None = None) -> str:
        """Return extracted text."""
        pass
