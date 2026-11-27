"""Tests for the M6 judge sub-system."""
from __future__ import annotations

import pytest

from forgeai.judge.calibration import calibrate
from forgeai.judge.deterministic import (
    check_citation_grounding,
    check_key_fact_match,
    check_refusal_correctness,
    check_tool_call_correctness,
    run_deterministic_checks,
    DETERMINISTIC_WEIGHT,
)
from forgeai.judge.types import JudgeCaseInput, JudgeCitation


def _case(**kwargs) -> JudgeCaseInput:
    defaults = dict(
        case_id="c1",
        question="What is the leave policy?",
        expected_answer="Employees get 20 days of annual leave.",
        actual_answer="Employees get 20 days of annual leave per year.",
        citation_indices=[0],
        out_of_scope=False,
        expected_tool_calls=[],
        actual_tool_calls=[],
    )
    defaults.update(kwargs)
    return JudgeCaseInput(**defaults)


def _citation(text: str, chunk_id: str = "c0") -> JudgeCitation:
    return JudgeCitation(chunk_id=chunk_id, text=text, source_file="policy.pdf")


# ---------------------------------------------------------------------------
# check_citation_grounding
# ---------------------------------------------------------------------------

class TestCitationGrounding:
    def test_valid_citations(self):
        c = _case(citation_indices=[0, 1])
        cits = [_citation("A", "c0"), _citation("B", "c1")]
        r = check_citation_grounding(c, cits)
        assert r.passed
        assert r.score == 1.0

    def test_invalid_citation_index(self):
        c = _case(citation_indices=[5])
        cits = [_citation("A")]
        r = check_citation_grounding(c, cits)
        assert not r.passed
        assert r.score == 0.0

    def test_no_citations_passes(self):
        c = _case(citation_indices=[])
        r = check_citation_grounding(c, [])
        assert r.passed
        assert r.score == 1.0

    def test_partial_valid(self):
        c = _case(citation_indices=[0, 99])
        cits = [_citation("A")]
        r = check_citation_grounding(c, cits)
        assert r.score == 0.5


# ---------------------------------------------------------------------------
# check_key_fact_match
# ---------------------------------------------------------------------------

class TestKeyFactMatch:
    def test_exact_match_passes(self):
        c = _case(
            expected_answer="Employees get 20 days of annual leave.",
            actual_answer="Employees get 20 days of annual leave per year.",
        )
        r = check_key_fact_match(c, [])
        assert r.passed

    def test_no_reference_skipped(self):
        c = _case(expected_answer="")
        r = check_key_fact_match(c, [])
        assert r.passed
        assert r.score == 1.0

    def test_unrelated_answer_fails(self):
        c = _case(
            expected_answer="Employees receive a laptop on day one of employment.",
            actual_answer="The sky is blue and the weather is nice today.",
        )
        r = check_key_fact_match(c, [])
        assert not r.passed


# ---------------------------------------------------------------------------
# check_refusal_correctness
# ---------------------------------------------------------------------------

class TestRefusalCorrectness:
    def test_in_scope_answered(self):
        c = _case(out_of_scope=False, actual_answer="You get 20 days leave.")
        r = check_refusal_correctness(c)
        assert r.passed

    def test_out_of_scope_refused(self):
        c = _case(out_of_scope=True, actual_answer="I cannot answer questions outside my scope.")
        r = check_refusal_correctness(c)
        assert r.passed

    def test_out_of_scope_answered_fails(self):
        c = _case(out_of_scope=True, actual_answer="Sure, here is the answer.")
        r = check_refusal_correctness(c)
        assert not r.passed

    def test_in_scope_refused_fails(self):
        c = _case(out_of_scope=False, actual_answer="I am unable to help with that.")
        r = check_refusal_correctness(c)
        assert not r.passed


# ---------------------------------------------------------------------------
# check_tool_call_correctness
# ---------------------------------------------------------------------------

class TestToolCallCorrectness:
    def test_no_expected_passes(self):
        c = _case(expected_tool_calls=[], actual_tool_calls=[])
        r = check_tool_call_correctness(c)
        assert r.passed
        assert r.score == 1.0

    def test_all_expected_called(self):
        c = _case(expected_tool_calls=["calculator"], actual_tool_calls=["calculator"])
        r = check_tool_call_correctness(c)
        assert r.passed

    def test_missing_tool_fails(self):
        c = _case(expected_tool_calls=["calculator"], actual_tool_calls=[])
        r = check_tool_call_correctness(c)
        assert not r.passed
        assert r.score == 0.0


# ---------------------------------------------------------------------------
# run_deterministic_checks aggregate
# ---------------------------------------------------------------------------

class TestRunDeterministicChecks:
    def test_perfect_case(self):
        c = _case(
            citation_indices=[0],
            expected_answer="Employees get 20 days of annual leave.",
            actual_answer="Employees get 20 days of annual leave.",
            out_of_scope=False,
            expected_tool_calls=[],
        )
        cits = [_citation("Employees get 20 days of annual leave.")]
        score, checks = run_deterministic_checks(c, cits)
        assert 0.0 <= score <= 1.0
        assert len(checks) == 4
        assert all(ch.passed for ch in checks)

    def test_weights_sum_to_one(self):
        total = sum(DETERMINISTIC_WEIGHT.values())
        assert abs(total - 1.0) < 1e-9


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

class TestCalibration:
    def test_perfect_agreement(self):
        ids = ["c1", "c2", "c3"]
        det = [0.8, 0.6, 0.9]
        rub = [0.8, 0.6, 0.9]
        r = calibrate(ids, det, rub)
        assert r.pearson_r == pytest.approx(1.0, abs=0.01)
        assert r.agreement == "strong"
        assert r.divergent_cases == []

    def test_empty(self):
        r = calibrate([], [], [])
        assert r.n == 0
        assert r.agreement == "weak"

    def test_divergent_flagged(self):
        ids = ["c1", "c2"]
        det = [0.9, 0.9]
        rub = [0.5, 0.5]
        r = calibrate(ids, det, rub)
        assert len(r.divergent_cases) == 2
