"""Open-Meteo HTTP API tool with domain allowlisting and timeouts."""

from __future__ import annotations

from typing import Any

import httpx

from forgeai.tools.base import Tool, ToolResult

_ALLOWED_HOST = "api.open-meteo.com"


class WeatherTool(Tool):
    name = "http_api"
    description = "Fetch real-time weather and forecast data from Open-Meteo."
    when_not_to_use = (
        "Do NOT use for internal company policies, HR inquiries, inventory catalogues, "
        "or questions unrelated to weather, temperature, or forecasts."
    )
    parameters = {
        "type": "object",
        "properties": {
            "latitude": {"type": "number", "description": "Latitude in decimal degrees"},
            "longitude": {"type": "number", "description": "Longitude in decimal degrees"},
            "current_weather": {"type": "boolean", "default": True},
        },
        "required": ["latitude", "longitude"],
    }

    def __init__(self, timeout: float = 10.0) -> None:
        self.timeout = timeout

    async def execute(self, **kwargs: Any) -> ToolResult:
        lat = kwargs.get("latitude")
        lon = kwargs.get("longitude")
        if lat is None or lon is None:
            return ToolResult(success=False, output=None, error="Latitude and longitude required")

        url = f"https://{_ALLOWED_HOST}/v1/forecast"
        params = {
            "latitude": lat,
            "longitude": lon,
            "current_weather": kwargs.get("current_weather", True),
        }

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.get(url, params=params)
                resp.raise_for_status()
                return ToolResult(success=True, output=resp.json())
        except Exception as exc:
            return ToolResult(success=False, output=None, error=f"Weather API error: {exc}")
