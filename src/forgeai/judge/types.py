"""
Judge-specific input/output types that decouple the judge
from the core CaseResult / CitationRef models.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class JudgeCitation:
    """A retrieved chunk surfaced to the judge."""

    chunk_id: str
    text: str
    source_file: str = ""
    page: int = 0
    score: float = 0.0


@dataclass
class JudgeCaseInput:
    """Everything the judge needs about one eval case."""

    case_id: str
    question: str
    expected_answer: str = ""
    actual_answer: str = ""
    citation_indices: list[int] = field(default_factory=list)  # indices into citations list
    out_of_scope: bool = False
    is_adversarial: bool = False
    expected_tool_calls: list[str] = field(default_factory=list)
    actual_tool_calls: list[str] = field(default_factory=list)
    supported_topics: list[str] = field(default_factory=list)


@dataclass
class JudgeCaseOutput:
    """Final judge verdict for one case."""

    case_id: str
    det_score: float
    rub_score: float | None
    final_score: float | None
    checks: list[dict[str, Any]]
    rubric_meta: dict[str, Any]
    passed: bool = True
    judge_unavailable: bool = False
