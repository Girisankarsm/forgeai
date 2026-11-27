"""Tool registry for registering and looking up tools."""

from __future__ import annotations

from typing import Any

from forgeai.tools.base import Tool
from forgeai.tools.calculator import CalculatorTool
from forgeai.tools.csv_lookup import CSVLookupTool
from forgeai.tools.current_date import CurrentDateTool
from forgeai.tools.weather import WeatherTool


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def list_tools(self) -> list[Tool]:
        return list(self._tools.values())

    def export_schemas(self) -> list[dict[str, Any]]:
        return [t.to_json_schema() for t in self._tools.values()]


def get_default_tool_registry() -> ToolRegistry:
    """Return registry populated with built-in tools."""
    registry = ToolRegistry()
    registry.register(CalculatorTool())
    registry.register(CSVLookupTool())
    registry.register(WeatherTool())
    registry.register(CurrentDateTool())
    return registry
