"""
Judge stage: orchestrates deterministic checks + LLM rubric judge,
produces a JudgeCaseOutput list and writes judge_report.json.
"""
from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Any, Sequence

from forgeai.judge.calibration import CalibrationReport, calibrate
from forgeai.judge.deterministic import run_deterministic_checks
from forgeai.judge.rubric import judge_with_rubric
from forgeai.judge.types import JudgeCaseInput, JudgeCaseOutput, JudgeCitation
from forgeai.llm.base import LLMClient

log = logging.getLogger(__name__)

DET_WEIGHT = 0.60
RUB_WEIGHT = 0.40


def _bootstrap_ci(
    scores: list[float],
    n_boot: int = 1000,
    alpha: float = 0.05,
) -> tuple[float, float]:
    if not scores:
        return 0.0, 0.0
    means = sorted(
        sum(random.choice(scores) for _ in scores) / len(scores)
        for _ in range(n_boot)
    )
    lo = means[int(alpha / 2 * n_boot)]
    hi = means[int((1 - alpha / 2) * n_boot)]
    return round(lo, 4), round(hi, 4)


async def run_judge(
    cases: Sequence[JudgeCaseInput],
    citations_per_case: dict[str, list[JudgeCitation]],
    llm: LLMClient,
    *,
    output_dir: Path,
    use_llm_rubric: bool = True,
) -> tuple[list[JudgeCaseOutput], CalibrationReport]:
    """
    Run the full judge pipeline.

    Returns:
        (list[JudgeCaseOutput], CalibrationReport)
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    case_ids: list[str] = []
    det_scores: list[float] = []
    rub_scores: list[float] = []
    final_scores: list[float] = []
    outputs: list[JudgeCaseOutput] = []

    for case in cases:
        cid = case.case_id
        cits = citations_per_case.get(cid, [])

        det_score, checks = run_deterministic_checks(case, cits)

        if use_llm_rubric:
            rub_score, rub_meta = await judge_with_rubric(case, llm)
        else:
            rub_score = det_score
            rub_meta = {"reason": "rubric_disabled"}

        final = DET_WEIGHT * det_score + RUB_WEIGHT * rub_score

        case_ids.append(cid)
        det_scores.append(det_score)
        rub_scores.append(rub_score)
        final_scores.append(final)

        outputs.append(
            JudgeCaseOutput(
                case_id=cid,
                det_score=round(det_score, 4),
                rub_score=round(rub_score, 4),
                final_score=round(final, 4),
                checks=[
                    {"name": c.name, "passed": c.passed, "score": round(c.score, 4), "reason": c.reason}
                    for c in checks
                ],
                rubric_meta=rub_meta,
            )
        )
        log.info("Judged %s → det=%.3f rub=%.3f final=%.3f", cid, det_score, rub_score, final)

    n = len(final_scores)
    mean_score = sum(final_scores) / n if n else 0.0
    ci_lo, ci_hi = _bootstrap_ci(final_scores)
    pass_count = sum(1 for s in final_scores if s >= 0.70)

    calib = calibrate(case_ids, det_scores, rub_scores)

    report: dict[str, Any] = {
        "summary": {
            "n": n,
            "mean_score": round(mean_score, 4),
            "ci_low": ci_lo,
            "ci_high": ci_hi,
            "passed": pass_count,
            "failed": n - pass_count,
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
                "case_id": o.case_id,
                "det_score": o.det_score,
                "rub_score": o.rub_score,
                "final_score": o.final_score,
                "checks": o.checks,
            }
            for o in outputs
        ],
    }

    out_path = output_dir / "judge_report.json"
    out_path.write_text(json.dumps(report, indent=2))
    log.info("Judge report → %s", out_path)

    return outputs, calib
