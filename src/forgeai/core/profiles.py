"""Evaluation profiles for local development and final scoring."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ProfileName = Literal["dev", "final"]


@dataclass(frozen=True)
class EvaluationProfile:
    name: ProfileName
    score_case_count: int
    optimizer_rounds: int
    judge_positions: int
    skip_deterministic_refusals: bool


PROFILES: dict[ProfileName, EvaluationProfile] = {
    "dev": EvaluationProfile(
        name="dev",
        score_case_count=20,
        optimizer_rounds=1,
        judge_positions=1,
        skip_deterministic_refusals=True,
    ),
    "final": EvaluationProfile(
        name="final",
        score_case_count=30,
        optimizer_rounds=3,
        judge_positions=2,
        skip_deterministic_refusals=True,
    ),
}


def get_profile(name: ProfileName) -> EvaluationProfile:
    return PROFILES[name]


def select_profile_cases(
    cases: list[dict[str, object]], profile: EvaluationProfile
) -> list[dict[str, object]]:
    """Select a deterministic, type-stratified scoring sample without altering evalset.json."""
    if len(cases) <= profile.score_case_count:
        return cases
    if profile.name == "final":
        return cases[: profile.score_case_count]

    answerable = [case for case in cases if case.get("case_type") == "answerable"]
    out_of_scope = [case for case in cases if case.get("case_type") == "out_of_scope"]
    edge = [case for case in cases if case.get("case_type") == "edge"]
    edge_quota = min(3, profile.score_case_count)
    out_of_scope_quota = min(6, (profile.score_case_count + 3) // 4)
    answerable_quota = profile.score_case_count - edge_quota - out_of_scope_quota
    selected = [
        *[case for case in answerable if case.get("requires_tool")],
        *[case for case in answerable if not case.get("requires_tool")],
    ][:answerable_quota]
    selected.extend(out_of_scope[:out_of_scope_quota])

    for edge_type in ("two_document", "ambiguous", "adversarial"):
        matching = [case for case in edge if case.get("edge_type") == edge_type]
        if matching and len(selected) < profile.score_case_count and edge_quota > 0:
            selected.append(matching[0])
            edge_quota -= 1

    selected_ids = {case.get("id") for case in selected}
    for case in cases:
        if len(selected) >= profile.score_case_count:
            break
        if case.get("id") not in selected_ids:
            selected.append(case)
            selected_ids.add(case.get("id"))
    return selected
