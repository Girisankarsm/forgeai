"""Position-swapped LLM rubric judge with raw-output retention."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from forgeai.judge.types import JudgeCaseInput
from forgeai.llm.base import LLMClient, Message

log = logging.getLogger(__name__)

RUBRIC_PROMPT_TEMPLATE = (
    Path(__file__).resolve().parents[3] / "prompts" / "judge_rubric.md"
).read_text(encoding="utf-8")
JUDGE_SYSTEM_PROMPT = (
    Path(__file__).resolve().parents[3] / "prompts" / "judge_system.md"
).read_text(encoding="utf-8")


class RubricScores(BaseModel):
    faithfulness: int = Field(ge=0, le=10)
    completeness: int = Field(ge=0, le=10)
    conciseness: int = Field(ge=0, le=10)
    tone: int = Field(ge=0, le=10)
    reasoning: str


CRITERION_WEIGHTS = {
    "faithfulness": 0.40,
    "completeness": 0.35,
    "conciseness": 0.15,
    "tone": 0.10,
}


def _scores_to_float(scores: RubricScores) -> float:
    raw = sum(CRITERION_WEIGHTS[key] * float(getattr(scores, key)) for key in CRITERION_WEIGHTS)
    return float(raw / 10.0)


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
    model: str,
    run_dir: Path | None = None,
    iteration: int = 0,
) -> tuple[float, dict[str, Any]]:
    """Score the candidate twice with order swapped and retain every raw response."""
    candidate = case.actual_answer or ""
    reference = case.expected_answer
    if not reference:
        return 0.0, {
            "reason": "missing_reference",
            "judge_unavailable": True,
            "raw_output": {"candidate_first": "", "reference_first": ""},
        }

    orders = (
        (
            "Candidate answer:\n{candidate}\n\nReference answer:\n{reference}",
            "candidate_first",
        ),
        (
            "Reference answer:\n{reference}\n\nCandidate answer:\n{candidate}",
            "reference_first",
        ),
    )
    parsed_scores: list[RubricScores] = []
    raw_outputs: dict[str, str] = {}
    errors: dict[str, str] = {}
    prompt_tokens = 0
    completion_tokens = 0

    for template, label in orders:
        prompt = RUBRIC_PROMPT_TEMPLATE.format(
            question=case.question,
            answer_order=template.format(candidate=candidate, reference=reference),
        )
        messages = [
            Message(role="system", content=JUDGE_SYSTEM_PROMPT),
            Message(role="user", content=prompt),
        ]
        started = time.perf_counter()
        try:
            response = await llm.complete(
                messages,
                model=model,
                temperature=0.0,
                response_format=RubricScores,
            )
            elapsed_ms = (time.perf_counter() - started) * 1000
            prompt_tokens += response.prompt_tokens
            completion_tokens += response.completion_tokens
            raw_outputs[label] = response.content
            if run_dir is not None:
                trace_entry = {
                    "ts": time.time(),
                    "stage": "judge",
                    "iteration": iteration,
                    "model": model,
                    "prompt_tokens": response.prompt_tokens,
                    "completion_tokens": response.completion_tokens,
                    "latency_ms": elapsed_ms,
                    "outcome": "response",
                    "case_id": case.case_id,
                    "position": label,
                }
                with (run_dir / "trace.jsonl").open("a", encoding="utf-8") as trace:
                    trace.write(json.dumps(trace_entry) + "\n")
            parsed_scores.append(RubricScores.model_validate_json(response.content))
        except ValidationError as exc:
            errors[label] = str(exc)
        except Exception as exc:
            errors[label] = str(exc)
            raw_outputs.setdefault(label, "")
            if run_dir is not None:
                trace_entry = {
                    "ts": time.time(),
                    "stage": "judge",
                    "iteration": iteration,
                    "model": model,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "latency_ms": (time.perf_counter() - started) * 1000,
                    "outcome": f"error:{type(exc).__name__}",
                    "case_id": case.case_id,
                    "position": label,
                }
                with (run_dir / "trace.jsonl").open("a", encoding="utf-8") as trace:
                    trace.write(json.dumps(trace_entry) + "\n")

    if errors:
        log.warning("Rubric judge unavailable for %s: %s", case.case_id, errors)
        return 0.0, {
            "reason": "judge_unavailable",
            "judge_unavailable": True,
            "errors": errors,
            "raw_output": raw_outputs,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        }

    score_before_penalty = sum(_scores_to_float(scores) for scores in parsed_scores) / len(
        parsed_scores
    )
    penalty = _length_penalty(candidate, reference)
    score = score_before_penalty * penalty
    return score, {
        "score_candidate_first": _scores_to_float(parsed_scores[0]),
        "score_reference_first": _scores_to_float(parsed_scores[1]),
        "avg_before_penalty": score_before_penalty,
        "length_penalty": penalty,
        "final_rubric_score": score,
        "reasoning_candidate_first": parsed_scores[0].reasoning,
        "reasoning_reference_first": parsed_scores[1].reasoning,
        "raw_output": raw_outputs,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
    }
