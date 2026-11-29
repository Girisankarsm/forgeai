"""Helpers for keeping scope instructions out of document-topic checks."""

from __future__ import annotations

import re
from collections.abc import Iterable

from forgeai.core.models import Requirements

_META_TOPIC_PATTERNS = (
    r"\bout[\s-]+of[\s-]+scope(?:[\s-]+(?:inquir(?:y|ies)|questions?|requests?|topics?))?\b",
    r"\banything\s+(?:that\s+)?(?:the\s+)?(?:policies|policy|documents?|manuals?)\s+"
    r"(?:do\s+not|don't|does\s+not|doesn't)\s+cover\b",
    r"\b(?:questions?|inquir(?:y|ies)|requests?|topics?)\s+(?:that\s+)?(?:are\s+)?"
    r"(?:not|never)\s+(?:explicitly\s+)?covered\b",
    r"\b(?:uncovered|unsupported)\s+(?:questions?|inquir(?:y|ies)|requests?|topics?)\b",
    r"\banything\s+(?:not\s+covered|uncovered)\b",
)


def is_meta_topic(topic: str) -> bool:
    """Return whether a topic describes scope instructions rather than subject matter."""
    normalized = " ".join(topic.casefold().split())
    return any(re.search(pattern, normalized) for pattern in _META_TOPIC_PATTERNS)


def filter_document_topics(topics: Iterable[str]) -> list[str]:
    """Drop empty, duplicate, or meta-instruction topics while preserving order."""
    filtered: list[str] = []
    seen: set[str] = set()
    for topic in topics:
        cleaned = topic.strip()
        normalized = " ".join(cleaned.casefold().split())
        if not normalized or normalized in seen or is_meta_topic(cleaned):
            continue
        seen.add(normalized)
        filtered.append(cleaned)
    return filtered


def filter_requirement_topics(requirements: Requirements) -> Requirements:
    """Return requirements with only document-groundable topics retained."""
    return requirements.model_copy(
        update={
            "must_answer_topics": filter_document_topics(requirements.must_answer_topics),
            "must_refuse_topics": filter_document_topics(requirements.must_refuse_topics),
        }
    )
