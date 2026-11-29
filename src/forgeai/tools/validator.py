"""Tool selection validator — deterministic second-step validation of LLM tool choices."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from forgeai.core.models import Requirements, ToolRef
from forgeai.tools.registry import ToolRegistry

if TYPE_CHECKING:
    from forgeai.ingest.loaders import LoadedDocument


@dataclass
class RejectedTool:
    tool_ref: ToolRef
    reason: str


@dataclass
class ToolValidationResult:
    accepted: list[ToolRef]
    rejected: list[RejectedTool]


# Keywords signaling genuine need for each tool
_TOOL_KEYWORDS: dict[str, list[str]] = {
    "calculator": [
        "calculate",
        "calculation",
        "arithmetic",
        "math",
        "quantity",
        "quantities",
        "unit price",
        "unit prices",
        "freight",
        "price",
        "prices",
        "pricing",
        "total",
        "totals",
        "cost",
        "costs",
        "sum",
        "discount",
        "tax",
        "quote",
        "subtotal",
        "margin",
        "formula",
        "multiply",
        "divide",
    ],
    "csv_lookup": [
        "csv",
        "tabular",
        "table",
        "catalogue",
        "catalog",
        "inventory",
        "availability",
        "spreadsheet",
        "part number",
        "parts",
        "part",
        "sku",
        "lead time",
        "lead times",
        "minimum order",
        "minimum orders",
        "database",
        "records",
        "rows",
        "columns",
        "spares",
    ],
    "http_api": [
        "weather",
        "forecast",
        "temperature",
        "rain",
        "precipitation",
        "climate",
        "meteorological",
        "wind",
        "humidity",
    ],
    "current_date": [
        "today",
        "current date",
        "current time",
        "expiry",
        "expires",
        "deadline",
        "tenure",
        "eligibility date",
        "effective date",
        "schedule",
        "calendar",
        "days since",
        "days until",
        "relative time",
    ],
}

# Negative contexts (immediate disqualifiers)
_DISQUALIFIERS: dict[str, list[str]] = {
    "http_api": [
        "hr policy",
        "human resources",
        "employee handbook",
        "vacation",
        "benefits",
        "spares",
        "procurement",
        "legal contract",
        "it support",
    ],
}


def _matches_keywords(text: str, keywords: list[str]) -> bool:
    text_lower = text.lower()
    for kw in keywords:
        pattern = rf"\b{re.escape(kw)}\b"
        if re.search(pattern, text_lower):
            return True
    return False


def infer_required_tool_names(
    requirements: Requirements,
    documents: list[LoadedDocument] | None = None,
) -> list[str]:
    """Derive the exact tool set from must-answer topics and the document manifest."""
    topics = " ".join(requirements.must_answer_topics)
    scope_and_topics = f"{requirements.scope} {topics}"
    has_csv = bool(documents and any(doc.doc_type.lower() == "csv" for doc in documents))

    required: list[str] = []
    if has_csv and _matches_keywords(
        topics,
        [
            "lookup",
            "look up",
            "catalogue",
            "catalog",
            "inventory",
            "availability",
            "stock",
            "part",
            "sku",
            "lead time",
            "lead times",
            "minimum order",
            "minimum orders",
            "supplier records",
        ],
    ):
        required.append("csv_lookup")
    if _matches_keywords(
        topics,
        [
            "total",
            "totals",
            "quantity",
            "quantities",
            "unit price",
            "unit prices",
            "freight",
            "arithmetic",
            "calculate",
            "calculation",
            "pricing",
            "price",
            "prices",
            "cost",
            "costs",
            "sum",
            "discount",
            "multiply",
            "divide",
        ],
    ):
        required.append("calculator")
    if _matches_keywords(
        scope_and_topics, ["weather", "forecast", "temperature", "rain", "wind"]
    ) and _matches_keywords(scope_and_topics, ["live", "real-time", "current"]):
        required.append("http_api")
    if _matches_keywords(
        scope_and_topics,
        [
            "today",
            "current date",
            "current time",
            "deadline",
            "expiry",
            "expires",
            "days until",
            "days since",
            "date calculation",
        ],
    ):
        required.append("current_date")
    return required


def validate_tool_selection(
    brief: str,
    requirements: Requirements,
    proposed_tools: list[ToolRef],
    registry: ToolRegistry,
    documents: list[LoadedDocument] | None = None,
) -> ToolValidationResult:
    """Deterministically validates proposed tools against brief, requirements, and docs.

    Rejects tools that lack explicit requirement justification or evidence.
    """
    accepted: list[ToolRef] = []
    rejected: list[RejectedTool] = []

    # Combine text context
    req_text = " ".join(
        [
            brief,
            requirements.scope,
            " ".join(requirements.must_answer_topics),
            " ".join(requirements.assumptions),
        ]
    )

    has_csv_docs = bool(documents and any(d.doc_type == "csv" for d in documents))

    for tool_ref in proposed_tools:
        # 1. Must exist in registry
        tool_obj = registry.get(tool_ref.name)
        if tool_obj is None:
            rejected.append(
                RejectedTool(
                    tool_ref=tool_ref,
                    reason=f"Tool '{tool_ref.name}' does not exist in registry.",
                )
            )
            continue

        name = tool_ref.name

        # 2. Check explicit disqualifiers
        if (
            name in _DISQUALIFIERS
            and _matches_keywords(req_text, _DISQUALIFIERS[name])
            and not _matches_keywords(brief, _TOOL_KEYWORDS["http_api"])
        ):
            rejected.append(
                RejectedTool(
                    tool_ref=tool_ref,
                    reason=(
                        f"Tool '{name}' is disqualified: context is incompatible "
                        f"(matches negative criteria)."
                    ),
                )
            )
            continue

        # 3. Check positive justification against brief and requirements
        keywords = _TOOL_KEYWORDS.get(name, [])

        is_justified = False
        if keywords and _matches_keywords(req_text, keywords):
            is_justified = True

        # CSV lookup can also be justified if CSV documents actually exist
        if name == "csv_lookup" and has_csv_docs:
            is_justified = True

        if not is_justified:
            rejected.append(
                RejectedTool(
                    tool_ref=tool_ref,
                    reason=(
                        f"Tool '{name}' rejected: neither brief nor requirements contain "
                        f"justifying evidence or keywords."
                    ),
                )
            )
            continue

        accepted.append(tool_ref)

    return ToolValidationResult(accepted=accepted, rejected=rejected)
