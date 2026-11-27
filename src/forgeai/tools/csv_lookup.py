"""CSV lookup tool — queries tabular datasets by column criteria."""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any

from forgeai.tools.base import Tool, ToolResult


class CSVLookupTool(Tool):
    name = "csv_lookup"
    description = "Search structured tabular CSV datasets by column name and filter query."
    when_not_to_use = (
        "Do NOT use when answers are contained in prose documents (PDF/Word/Markdown) "
        "or for general unstructured text."
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Search term or filter value",
            },
            "column": {
                "type": "string",
                "description": "Optional column name to match against",
            },
            "csv_path": {
                "type": "string",
                "description": "Path to the CSV file",
            },
        },
        "required": ["query"],
    }

    def __init__(self, default_csv_path: Path | None = None) -> None:
        self.default_csv_path = default_csv_path

    async def execute(self, **kwargs: Any) -> ToolResult:
        query = str(kwargs.get("query", "")).strip().lower()
        column = kwargs.get("column")
        csv_path_str = kwargs.get("csv_path")

        target_path = Path(csv_path_str) if csv_path_str else self.default_csv_path
        if not target_path or not target_path.exists():
            return ToolResult(
                success=False,
                output=None,
                error="CSV file path not found or not specified",
            )

        try:
            text = target_path.read_text(encoding="utf-8", errors="replace")
            reader = csv.DictReader(io.StringIO(text))
            matches: list[dict[str, str]] = []

            for row in reader:
                if column and column in row:
                    val = str(row[column]).lower()
                    if query in val:
                        matches.append(dict(row))
                else:
                    # Search across all values in the row
                    if any(query in str(v).lower() for v in row.values()):
                        matches.append(dict(row))

                if len(matches) >= 50:
                    break

            return ToolResult(success=True, output=matches)
        except Exception as exc:
            return ToolResult(success=False, output=None, error=f"CSV lookup failed: {exc}")
