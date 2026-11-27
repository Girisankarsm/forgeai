"""Current date and timestamp tool."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from forgeai.tools.base import Tool, ToolResult


class CurrentDateTool(Tool):
    name = "current_date"
    description = "Provides the current UTC date, time, and day of week."
    when_not_to_use = (
        "Do NOT use when questions do not require real-time date, calendar calculation, "
        "or relative duration assessment."
    )
    parameters = {
        "type": "object",
        "properties": {},
    }

    async def execute(self, **kwargs: Any) -> ToolResult:
        now = datetime.now(UTC)
        data = {
            "iso": now.isoformat(),
            "date": now.strftime("%Y-%m-%d"),
            "time": now.strftime("%H:%M:%S UTC"),
            "day_of_week": now.strftime("%A"),
            "year": now.year,
        }
        return ToolResult(success=True, output=data)
