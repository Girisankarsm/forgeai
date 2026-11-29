"""Tests for dev/final evaluation profiles."""

from forgeai.core.profiles import get_profile, select_profile_cases


def test_dev_profile_selects_stratified_20_without_changing_evalset():
    cases = [
        {"id": f"answer-{index}", "case_type": "answerable", "requires_tool": index < 3}
        for index in range(18)
    ]
    cases.extend({"id": f"oos-{index}", "case_type": "out_of_scope"} for index in range(6))
    cases.extend(
        [
            {"id": "two-doc", "case_type": "edge", "edge_type": "two_document"},
            {"id": "ambiguous", "case_type": "edge", "edge_type": "ambiguous"},
            {"id": "adversarial", "case_type": "edge", "edge_type": "adversarial"},
            {"id": "extra-edge", "case_type": "edge", "edge_type": "two_document"},
        ]
    )
    selected = select_profile_cases(cases, get_profile("dev"))

    assert len(selected) == 20
    assert sum(case.get("case_type") == "answerable" for case in selected) == 12
    assert sum(case.get("case_type") == "out_of_scope" for case in selected) == 5
    assert sum(case.get("case_type") == "edge" for case in selected) == 3
    assert len(cases) == 28
    assert get_profile("dev").optimizer_rounds == 1
    assert get_profile("dev").judge_positions == 1


def test_final_profile_keeps_first_30_and_uses_both_judge_positions():
    cases = [{"id": str(index)} for index in range(35)]
    selected = select_profile_cases(cases, get_profile("final"))
    assert len(selected) == 30
    assert selected == cases[:30]
    assert get_profile("final").optimizer_rounds == 3
    assert get_profile("final").judge_positions == 2
