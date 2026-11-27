"""LLM rubric judge with position-bias swap and length normalisation."""
from __future__ import annotations

import logging
from typing import Any

from pydantic import BaseModel, Field

from forgeai.judge.types import JudgeCaseInput
from forgeai.llm.base import LLMClient
from forgeai.llm.structured import structured_call

log = logging.getLogger(__name__)

RUBRIC_PROMPT_TEMPLATE = """\
You are a neutral evaluation judge. Score the following answer against the
reference answer on a scale of 0–10 for each criterion.

Criteria:
  - faithfulness   : Does the answer only state facts supported by the source?
  - completeness   : Does the answer address all key points in the reference?
  - conciseness    : Is the answer free of irrelevant padding?
  - tone           : Is the answer professional and clear?

Question: {question}

Reference answer (ground truth):
{reference}

Candidate answer (A):
{candidate_a}

Candidate answer (B):
{candidate_b}

Return JSON: {{"faithfulness": int, "completeness": int, "conciseness": int, "tone": int, "winner": "A"|"B"|"tie", "reasoning": str}}
"""


class RubricScores(BaseModel):
    faithfulness: int = Field(ge=0, le=10)
    completeness: int = Field(ge=0, le=10)
    conciseness: int = Field(ge=0, le=10)
    tone: int = Field(ge=0, le=10)
    winner: str = Field(pattern=r"^(A|B|tie)$")
    reasoning: str


CRITERION_WEIGHTS = {
    "faithfulness": 0.40,
    "completeness": 0.35,
    "conciseness": 0.15,
    "tone": 0.10,
}


def _scores_to_float(scores: RubricScores) -> float:
    raw = sum(CRITERION_WEIGHTS[k] * getattr(scores, k) for k in CRITERION_WEIGHTS)
    return raw / 10.0


def _length_penalty(candidate: str, reference: str) -> float:
    if not reference:
        return 1.0
    ratio = len(candidate) / max(len(reference), 1)
    if ratio <= 3.0:
        return 1.0
    return max(0.7, 1.0 - (ratio - 3.0) * 0.05)


async def judge_with_rubric(
    case: JudgeCaseInput,
    llm: LLMClient,
    *,
    fallback_score: float = 0.5,
) -> tuple[float, dict[str, Any]]:
    """Call LLM rubric judge with A/B swap; returns (score [0,1], metadata)."""
    reference = case.expected_answer
    candidate = case.actual_answer or ""

    if not reference:
        return fallback_score, {"reason": "no_reference"}

    async def _call(a: str, b: str) -> RubricScores | None:
        prompt = RUBRIC_PROMPT_TEMPLATE.format(
            question=case.question,
            reference=reference,
            candidate_a=a,
            candidate_b=b,
        )
        return await structured_call(
            llm=llm,
            prompt=prompt,
            schema=RubricScores,
            system="You are a strict, neutral evaluation judge. Output only valid JSON.",
            max_retries=3,
        )

    scores_ab = await _call(candidate, reference)
    scores_ba = await _call(reference, candidate)

    if scores_ab is None and scores_ba is None:
        log.warning("Rubric judge failed for case %s — using fallback.", case.case_id)
        return fallback_score, {"reason": "llm_failure"}

    score_ab = _scores_to_float(scores_ab) if scores_ab else fallback_score
    score_ba = _scores_to_float(scores_ba) if scores_ba else fallback_score
    avg_score = (score_ab + score_ba) / 2.0
    penalty = _length_penalty(candidate, reference)
    final = avg_score * penalty

    return final, {
        "score_ab": score_ab,
        "score_ba": score_ba,
        "avg_before_penalty": avg_score,
        "length_penalty": penalty,
        "final_rubric_score": final,
        "reasoning_ab": scores_ab.reasoning if scores_ab else None,
        "reasoning_ba": scores_ba.reasoning if scores_ba else None,
    }
