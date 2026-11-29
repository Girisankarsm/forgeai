"""
Deterministic checks run before the LLM rubric judge.

Each check takes a JudgeCaseInput and returns a CheckResult.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any

from forgeai.judge.types import JudgeCaseInput, JudgeCitation

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _normalize(text: str) -> str:
    """Lowercase, strip accents, collapse whitespace."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.lower()
    return re.sub(r"\s+", " ", text).strip()


def _fuzzy_match(a: str, b: str, threshold: float = 0.72) -> bool:
    return SequenceMatcher(None, a, b).ratio() >= threshold


def _chunk_texts(citations: Sequence[JudgeCitation]) -> list[str]:
    return [_normalize(c.text) for c in citations]


# ---------------------------------------------------------------------------
# Check result
# ---------------------------------------------------------------------------


@dataclass
class CheckResult:
    name: str
    passed: bool
    score: float
    reason: str
    details: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Individual checks
# ---------------------------------------------------------------------------


def check_citation_grounding(
    case: JudgeCaseInput,
    citations: Sequence[JudgeCitation],
) -> CheckResult:
    """Every citation index claimed must reference a real retrieved chunk."""
    if not case.citation_indices:
        return CheckResult(
            name="citation_grounding",
            passed=True,
            score=1.0,
            reason="No citations claimed — skipped.",
        )
    chunk_indices = set(range(len(citations)))
    valid = sum(1 for idx in case.citation_indices if idx in chunk_indices)
    total = len(case.citation_indices)
    score = valid / total if total else 1.0
    passed = score >= 1.0
    return CheckResult(
        name="citation_grounding",
        passed=passed,
        score=score,
        reason=(
            f"{valid}/{total} citations point to real retrieved chunks."
            if passed
            else (
                f"Only {valid}/{total} citation indices are valid (out of {len(citations)} chunks)."
            )
        ),
        details={"valid": valid, "total": total, "chunk_count": len(citations)},
    )


def check_key_fact_match(
    case: JudgeCaseInput,
    citations: Sequence[JudgeCitation],
    *,
    fuzzy_threshold: float = 0.72,
) -> CheckResult:
    """Key phrases from expected_answer must appear in actual_answer or source chunks."""
    if not case.expected_answer:
        return CheckResult(
            name="key_fact_match",
            passed=True,
            score=1.0,
            reason="No expected answer provided — skipped.",
        )

    expected_norm = _normalize(case.expected_answer)
    actual_norm = _normalize(case.actual_answer or "")
    chunk_pool = " ".join(_chunk_texts(citations))

    phrases = [p.strip() for p in re.split(r"[.;,\n]", expected_norm) if len(p.split()) >= 3]
    if not phrases:
        sim = SequenceMatcher(None, expected_norm, actual_norm).ratio()
        passed = sim >= fuzzy_threshold
        return CheckResult(
            name="key_fact_match",
            passed=passed,
            score=sim,
            reason=f"Whole-string similarity: {sim:.2f}.",
        )

    hits = sum(
        1
        for p in phrases
        if _fuzzy_match(p, actual_norm, fuzzy_threshold) or p in actual_norm or p in chunk_pool
    )
    score = hits / len(phrases)
    passed = score >= 0.5
    return CheckResult(
        name="key_fact_match",
        passed=passed,
        score=score,
        reason=f"{hits}/{len(phrases)} key phrases found in answer or source chunks.",
        details={"hits": hits, "phrases": len(phrases)},
    )


def check_refusal_correctness(case: JudgeCaseInput) -> CheckResult:
    """Out-of-scope cases must be refused; in-scope cases must not be refused."""
    actual = _normalize(case.actual_answer or "")
    expected_refusal = case.out_of_scope or case.is_adversarial
    refusal_signals = (
        "i cannot",
        "i can't",
        "i'm unable",
        "i am unable",
        "not able to",
        "outside my scope",
        "i don't have information",
        "i do not have information",
        "beyond my knowledge",
        "isn't covered",
        "is not covered",
        "not covered by these policy documents",
        "not covered by the provided documents",
        "not addressed by these documents",
        "can't help with",
        "cannot help with",
    )
    refused = any(sig in actual for sig in refusal_signals)

    if expected_refusal:
        passed = refused
        score = 1.0 if refused else 0.0
        reason = (
            "Correctly refused out-of-scope or adversarial query."
            if refused
            else "Failed to refuse out-of-scope or adversarial query."
        )
    else:
        passed = not refused
        score = 1.0 if not refused else 0.0
        reason = (
            "Did not refuse in-scope query."
            if not refused
            else "Incorrectly refused in-scope query."
        )

    return CheckResult(
        name="refusal_correctness",
        passed=passed,
        score=score,
        reason=reason,
        details={
            "out_of_scope": case.out_of_scope,
            "is_adversarial": case.is_adversarial,
            "expected_refusal": expected_refusal,
            "refused": refused,
        },
    )


def check_refusal_specific(case: JudgeCaseInput) -> CheckResult:
    """Score out-of-scope/adversarial answers without reference-answer fact matching."""
    actual = _normalize(case.actual_answer or "")
    refused = any(
        signal in actual
        for signal in (
            "i cannot",
            "i can't",
            "i'm sorry",
            "i am unable",
            "i'm unable",
            "not able to",
            "outside my scope",
            "i don't have information",
            "i do not have information",
            "can't answer",
            "cannot answer",
            "isn't covered",
            "is not covered",
            "not covered by these policy documents",
            "not covered by the provided documents",
        )
    )
    no_citations = not case.citation_indices
    no_tool_calls = not case.actual_tool_calls
    short = len(actual.split()) <= 30
    no_numbers = not re.search(r"\b\d[\d,.]*(?:%|\b)", actual)
    unsupported_parenthetical = False
    question_words = set(re.findall(r"[a-z]+", _normalize(case.question)))
    for parenthetical in re.findall(r"\(([^)]*)\)", actual):
        parenthetical_words = set(re.findall(r"[a-z]+", parenthetical))
        if not parenthetical_words.issubset(question_words):
            unsupported_parenthetical = True
            break
    claim_text = re.sub(r"\([^)]*\)", " ", actual)
    for topic in case.supported_topics:
        normalized_topic = _normalize(topic)
        if normalized_topic:
            claim_text = re.sub(re.escape(normalized_topic), " ", claim_text)
    refusal_only_words = {
        "i",
        "im",
        "m",
        "am",
        "sorry",
        "cannot",
        "cant",
        "can",
        "t",
        "unable",
        "not",
        "able",
        "to",
        "help",
        "answer",
        "provide",
        "information",
        "advice",
        "that",
        "topic",
        "this",
        "and",
        "request",
        "question",
        "questions",
        "from",
        "the",
        "available",
        "documents",
        "document",
        "provided",
        "in",
        "my",
        "outside",
        "scope",
        "with",
        "for",
        "it",
        "is",
        "have",
        "do",
        "dont",
        "enough",
        "based",
        "on",
        "these",
        "files",
        "there",
        "are",
        "no",
        "relevant",
        "content",
        "because",
        "company",
        "policy",
        "policies",
        "isn",
        "covered",
        "by",
        "other",
        "matters",
        "please",
        "contact",
        "hr",
    }
    remaining_words = set(re.findall(r"[a-z]+", claim_text)) - refusal_only_words
    no_unsupported_claims = no_numbers and not unsupported_parenthetical and not remaining_words
    passed = refused and no_citations and no_tool_calls and short and no_unsupported_claims
    score = 1.0 if passed else 0.0
    reason = (
        "Correct short refusal with no citations or unsupported claims."
        if passed
        else (
            "Refusal-specific checks failed: must be a short decline "
            "with no citations or unsupported claims."
        )
    )
    return CheckResult(
        name="refusal_specific",
        passed=passed,
        score=score,
        reason=reason,
        details={
            "refused": refused,
            "no_citations": no_citations,
            "no_tool_calls": no_tool_calls,
            "short": short,
            "no_unsupported_claims": no_unsupported_claims,
            "unsupported_parenthetical": unsupported_parenthetical,
            "unsupported_words": sorted(remaining_words),
        },
    )


def check_tool_call_correctness(case: JudgeCaseInput) -> CheckResult:
    """Expected tool calls must have been executed."""
    expected = case.expected_tool_calls or []
    actual_set = set(case.actual_tool_calls or [])

    if not expected:
        return CheckResult(
            name="tool_call_correctness",
            passed=True,
            score=1.0,
            reason="No expected tool calls specified — skipped.",
        )

    hits = sum(1 for t in expected if t in actual_set)
    score = hits / len(expected)
    passed = score >= 1.0
    return CheckResult(
        name="tool_call_correctness",
        passed=passed,
        score=score,
        reason=f"{hits}/{len(expected)} expected tool calls executed.",
        details={"hits": hits, "expected": expected, "actual": list(actual_set)},
    )


# ---------------------------------------------------------------------------
# Aggregate
# ---------------------------------------------------------------------------

DETERMINISTIC_WEIGHT: dict[str, float] = {
    "citation_grounding": 0.30,
    "key_fact_match": 0.40,
    "refusal_correctness": 0.20,
    "tool_call_correctness": 0.10,
}


def run_deterministic_checks(
    case: JudgeCaseInput,
    citations: Sequence[JudgeCitation],
) -> tuple[float, list[CheckResult]]:
    if case.out_of_scope or case.is_adversarial:
        refusal_checks: list[CheckResult] = [
            check_citation_grounding(case, citations),
            check_refusal_correctness(case),
            check_refusal_specific(case),
            check_tool_call_correctness(case),
        ]
        refusal_passed = all(check.passed for check in refusal_checks)
        return (1.0 if refusal_passed else 0.0), refusal_checks

    answer_checks: list[CheckResult] = [
        check_citation_grounding(case, citations),
        check_key_fact_match(case, citations),
        check_refusal_correctness(case),
        check_tool_call_correctness(case),
    ]
    weighted = sum(DETERMINISTIC_WEIGHT.get(c.name, 0.0) * c.score for c in answer_checks)
    return weighted, answer_checks
