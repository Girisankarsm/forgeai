"""Base classes and schemas for tools."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass
class ToolResult:
    success: bool
    output: Any
    error: str | None = None

    def to_string(self) -> str:
        if not self.success:
            return f"Error: {self.error}"
        if isinstance(self.output, str):
            return self.output
        import json

        return json.dumps(self.output, default=str)


class Tool(ABC):
    """Abstract base class for all callable tools."""

    name: str
    description: str
    when_not_to_use: str
    parameters: dict[str, Any]

    @abstractmethod
    async def execute(self, **kwargs: Any) -> ToolResult:
        """Execute the tool safely and return a ToolResult."""
        ...

    def to_json_schema(self) -> dict[str, Any]:
        """Export as OpenAI/JSON compatible tool schema."""
        return {
            "name": self.name,
            "description": f"{self.description} (When NOT to use: {self.when_not_to_use})",
            "parameters": self.parameters,
        }
