"""
Judge stage: orchestrates deterministic checks + LLM rubric judge,
produces a JudgeCaseOutput list and writes judge_report.json.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from forgeai.judge.calibration import CalibrationReport, calibrate
from forgeai.judge.deterministic import run_deterministic_checks
from forgeai.judge.rubric import judge_with_rubric
from forgeai.judge.types import JudgeCaseInput, JudgeCaseOutput, JudgeCitation
from forgeai.llm.base import LLMClient
from forgeai.settings import get_settings

log = logging.getLogger(__name__)

DET_WEIGHT = 0.60
RUB_WEIGHT = 0.40


def _wilson_interval(
    successes: int, total: int, *, z: float = 1.959963984540054
) -> tuple[float, float]:
    """Return a two-sided Wilson score interval for a binomial pass rate."""
    if total == 0:
        return 0.0, 0.0
    proportion = successes / total
    z_squared = z * z
    denominator = 1 + z_squared / total
    center = (proportion + z_squared / (2 * total)) / denominator
    margin = (
        z
        * math.sqrt(proportion * (1 - proportion) / total + z_squared / (4 * total * total))
        / denominator
    )
    return center - margin, center + margin


async def run_judge(
    cases: Sequence[JudgeCaseInput],
    citations_per_case: dict[str, list[JudgeCitation]],
    llm: LLMClient,
    *,
    output_dir: Path,
    use_llm_rubric: bool = True,
    judge_model: str | None = None,
    trace_dir: Path | None = None,
    iteration: int = 0,
    ci_seed: int = 42,
    max_concurrency: int | None = None,
    judge_positions: int = 2,
    skip_deterministic_refusals: bool = True,
) -> tuple[list[JudgeCaseOutput], CalibrationReport]:
    """
    Run the full judge pipeline.

    Returns:
        (list[JudgeCaseOutput], CalibrationReport)
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    selected_judge_model = judge_model or get_settings().role_config("judge").model
    selected_max_concurrency = (
        max_concurrency if max_concurrency is not None else get_settings().model_call_concurrency
    )
    if selected_max_concurrency < 1:
        raise ValueError("Judge concurrency must be at least one.")
    if judge_positions not in (1, 2):
        raise ValueError("Judge positions must be one or two.")
    rubric_semaphore = asyncio.Semaphore(selected_max_concurrency)
    started_at = time.time()
    started_clock = time.perf_counter()
    if trace_dir is not None:
        trace_dir.mkdir(parents=True, exist_ok=True)
        with (trace_dir / "trace.jsonl").open("a", encoding="utf-8") as trace:
            trace.write(
                json.dumps(
                    {
                        "timestamp": started_at,
                        "event": "stage_started",
                        "role": "judge",
                        "data": {"stage": "judge", "iteration": iteration},
                    }
                )
                + "\n"
            )

    async def evaluate_case(case: JudgeCaseInput) -> JudgeCaseOutput:
        cid = case.case_id
        cits = citations_per_case.get(cid, [])

        det_score, checks = run_deterministic_checks(case, cits)
        refusal_check = next(
            (check for check in checks if check.name == "refusal_correctness"),
            None,
        )
        answer = case.actual_answer.strip()
        refusal_specific = case.out_of_scope or case.is_adversarial
        clear_refusal = (
            skip_deterministic_refusals
            and refusal_specific
            and not case.citation_indices
            and refusal_check is not None
            and refusal_check.passed
            and len(answer.split()) <= 30
            and len(re.findall(r"[.!?](?:\s|$)", answer)) <= 2
            and not re.search(r"\d", answer)
        )

        if refusal_specific:
            rub_score = det_score
            rub_meta = {
                "reason": "deterministic_refusal_specific",
                "rubric_skipped": True,
            }
        elif clear_refusal:
            rub_score = det_score
            rub_meta = {"reason": "deterministic_clear_refusal", "rubric_skipped": True}
        elif use_llm_rubric:
            async with rubric_semaphore:
                rub_score, rub_meta = await judge_with_rubric(
                    case,
                    llm,
                    model=selected_judge_model,
                    run_dir=trace_dir or output_dir,
                    iteration=iteration,
                    positions=judge_positions,
                )
        else:
            rub_score = det_score
            rub_meta = {"reason": "rubric_disabled"}

        is_unavailable = bool(rub_meta.get("judge_unavailable"))
        if is_unavailable:
            log.warning("Case %s marked judge_unavailable — excluded from score.", cid)
            return JudgeCaseOutput(
                case_id=cid,
                det_score=det_score,
                rub_score=None,
                final_score=None,
                checks=[
                    {
                        "name": c.name,
                        "passed": c.passed,
                        "score": c.score,
                        "reason": c.reason,
                    }
                    for c in checks
                ],
                rubric_meta=rub_meta,
                judge_unavailable=True,
            )

        final = DET_WEIGHT * det_score + RUB_WEIGHT * rub_score
        refusal_correct = (case.out_of_scope or case.is_adversarial) and all(
            check.passed for check in checks
        )

        log.info("Judged %s → det=%.3f rub=%.3f final=%.3f", cid, det_score, rub_score, final)
        return JudgeCaseOutput(
            case_id=cid,
            det_score=det_score,
            rub_score=rub_score,
            final_score=final,
            checks=[
                {
                    "name": c.name,
                    "passed": c.passed,
                    "score": c.score,
                    "reason": c.reason,
                }
                for c in checks
            ],
            rubric_meta=rub_meta,
            passed=(
                (refusal_correct and final >= 0.70)
                if (case.out_of_scope or case.is_adversarial)
                else (
                    final >= 0.70
                    and all(
                        check.passed
                        for check in checks
                        if check.name == "refusal_correctness"
                    )
                )
            ),
            judge_unavailable=False,
        )

    outputs = list(await asyncio.gather(*(evaluate_case(case) for case in cases)))
    scored_outputs = [output for output in outputs if not output.judge_unavailable]
    case_ids = [output.case_id for output in scored_outputs]
    det_scores = [output.det_score for output in scored_outputs]
    rub_scores = [output.rub_score for output in scored_outputs if output.rub_score is not None]
    final_scores = [
        output.final_score for output in scored_outputs if output.final_score is not None
    ]
    judge_unavailable_count = len(outputs) - len(scored_outputs)

    n = len(final_scores)
    mean_score = sum(final_scores) / n if n else 0.0
    passing_outputs = [
        output
        for output in outputs
        if not output.judge_unavailable and output.passed and output.final_score is not None
    ]
    pass_count = len(passing_outputs)
    pass_rate = pass_count / n if n else 0.0
    ci_lo, ci_hi = _wilson_interval(pass_count, n)

    calib = calibrate(case_ids, det_scores, rub_scores)
    prompt_token_total = sum(int(output.rubric_meta.get("prompt_tokens", 0)) for output in outputs)
    completion_token_total = sum(
        int(output.rubric_meta.get("completion_tokens", 0)) for output in outputs
    )

    report: dict[str, Any] = {
        "summary": {
            "n": n,
            "mean_score": mean_score,
            "pass_rate": pass_rate,
            "pass_rate_ci_low": ci_lo,
            "pass_rate_ci_high": ci_hi,
            "ci_method": "wilson",
            "ci_seed": ci_seed,
            "passed": pass_count,
            "failed": n - pass_count,
            "judge_unavailable_count": judge_unavailable_count,
            "prompt_tokens": prompt_token_total,
            "completion_tokens": completion_token_total,
            "rubric_skipped_count": sum(
                bool(output.rubric_meta.get("rubric_skipped")) for output in outputs
            ),
            "judge_positions": judge_positions,
            "passed_formula": (
                "refusal cases: deterministic refusal-specific checks all pass "
                "AND final_score >= 0.70; answer cases: final_score >= 0.70 "
                "AND refusal correctness passes"
            ),
        },
        "calibration": {
            "pearson_r": calib.pearson_r,
            "mean_det": calib.mean_det,
            "mean_rub": calib.mean_rub,
            "divergent_cases": calib.divergent_cases,
            "agreement": calib.agreement,
        },
        "cases": [
            {
                "case_id": output.case_id,
                "question": case.question,
                "expected_answer": case.expected_answer,
                "actual_answer": case.actual_answer,
                "out_of_scope": case.out_of_scope,
                "det_score": output.det_score,
                "rub_score": output.rub_score,
                "final_score": output.final_score,
                "checks": output.checks,
                "passed": output.passed,
                "judge_unavailable": output.judge_unavailable,
                "rubric_meta": output.rubric_meta,
            }
            for case in cases
            for output in outputs
            if output.case_id == case.case_id
        ],
    }

    out_path = output_dir / "judge_report.json"
    out_path.write_text(json.dumps(report, indent=2))
    log.info("Judge report → %s", out_path)
    if trace_dir is not None:
        with (trace_dir / "trace.jsonl").open("a", encoding="utf-8") as trace:
            trace.write(
                json.dumps(
                    {
                        "timestamp": time.time(),
                        "event": "stage_done",
                        "role": "judge",
                        "data": {
                            "stage": "judge",
                            "iteration": iteration,
                            "duration_ms": (time.perf_counter() - started_clock) * 1000,
                            "prompt_tokens": prompt_token_total,
                            "completion_tokens": completion_token_total,
                            "cases_scored": n,
                            "judge_unavailable_count": judge_unavailable_count,
                        },
                    }
                )
                + "\n"
            )

    return outputs, calib
