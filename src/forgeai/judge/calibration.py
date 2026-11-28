"""
Judge calibration: measures agreement between deterministic and rubric scores,
reports Pearson correlation, and flags cases where they diverge strongly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class CalibrationReport:
    n: int
    pearson_r: float
    mean_det: float
    mean_rub: float
    divergent_cases: list[str]  # case_ids where |det - rub| > 0.3
    agreement: str  # "strong" / "moderate" / "weak"


def _pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0 or dy == 0:
        return 0.0
    return num / (dx * dy)


def calibrate(
    case_ids: list[str],
    det_scores: list[float],
    rub_scores: list[float],
    *,
    divergence_threshold: float = 0.30,
) -> CalibrationReport:
    n = len(case_ids)
    if n == 0:
        return CalibrationReport(
            n=0,
            pearson_r=0.0,
            mean_det=0.0,
            mean_rub=0.0,
            divergent_cases=[],
            agreement="weak",
        )
    r = _pearson(det_scores, rub_scores)
    divergent = [
        cid
        for cid, d, rb in zip(case_ids, det_scores, rub_scores, strict=True)
        if abs(d - rb) > divergence_threshold
    ]
    agreement = "strong" if r >= 0.70 else ("moderate" if r >= 0.40 else "weak")
    return CalibrationReport(
        n=n,
        pearson_r=round(r, 4),
        mean_det=round(sum(det_scores) / n, 4),
        mean_rub=round(sum(rub_scores) / n, 4),
        divergent_cases=divergent,
        agreement=agreement,
    )
