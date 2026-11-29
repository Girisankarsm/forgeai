"""Tests for the M6 judge sub-system."""

from __future__ import annotations

import asyncio
import json

import pytest
from pydantic import BaseModel

from forgeai.core.metrics import wilson_interval as _wilson_interval
from forgeai.core.models import FailureCategory
from forgeai.judge.calibration import calibrate
from forgeai.judge.deterministic import (
    DETERMINISTIC_WEIGHT,
    check_citation_grounding,
    check_key_fact_match,
    check_refusal_correctness,
    check_refusal_specific,
    check_tool_call_correctness,
    run_deterministic_checks,
)
from forgeai.judge.judge_stage import run_judge
from forgeai.judge.types import JudgeCaseInput, JudgeCaseOutput, JudgeCitation
from forgeai.llm.base import LLMResponse, Message
from forgeai.llm.fake import FakeLLMClient
from forgeai.optimizer.classifier import classify_failure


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


@pytest.mark.asyncio
async def test_judge_trace_records_optimizer_iteration(tmp_path):
    fake = FakeLLMClient()
    rubric_output = {
        "faithfulness": 9,
        "completeness": 9,
        "conciseness": 9,
        "tone": 9,
        "reasoning": "The answer matches the reference.",
    }
    fake.enqueue_json(rubric_output)
    fake.enqueue_json(rubric_output)

    await run_judge(
        cases=[_case()],
        citations_per_case={"c1": []},
        llm=fake,
        output_dir=tmp_path / "iteration_2",
        trace_dir=tmp_path,
        judge_model="judge",
        iteration=2,
    )

    trace_rows = [json.loads(line) for line in (tmp_path / "trace.jsonl").read_text().splitlines()]
    rubric_rows = [row for row in trace_rows if row.get("stage") == "judge"]
    assert len(rubric_rows) == 2
    assert all(row["role"] == "judge" for row in rubric_rows)
    assert all(row["prompt_hash"] for row in rubric_rows)
    assert [row["iteration"] for row in rubric_rows] == [2, 2]
    assert all(row["prompt_tokens"] > 0 for row in rubric_rows)


@pytest.mark.asyncio
async def test_judge_bounds_concurrent_rubric_calls(tmp_path):
    class ConcurrentFake(FakeLLMClient):
        def __init__(self):
            super().__init__()
            self.active_calls = 0
            self.max_active_calls = 0

        async def complete(
            self,
            messages: list[Message],
            *,
            model: str,
            temperature: float = 0.0,
            max_tokens: int = 2048,
            timeout: float = 60.0,
            response_format: type[BaseModel] | None = None,
        ) -> LLMResponse:
            self.active_calls += 1
            self.max_active_calls = max(self.max_active_calls, self.active_calls)
            try:
                await asyncio.sleep(0.005)
                return await super().complete(
                    messages,
                    model=model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=timeout,
                    response_format=response_format,
                )
            finally:
                self.active_calls -= 1

    fake = ConcurrentFake()
    rubric_output = {
        "faithfulness": 9,
        "completeness": 9,
        "conciseness": 9,
        "tone": 9,
        "reasoning": "The answer matches the reference.",
    }
    cases = [_case(case_id=f"case-{index}") for index in range(4)]
    for _ in range(len(cases) * 2):
        fake.enqueue_json(rubric_output)

    outputs, _ = await run_judge(
        cases=cases,
        citations_per_case={case.case_id: [] for case in cases},
        llm=fake,
        output_dir=tmp_path,
        judge_model="judge",
        max_concurrency=2,
    )

    assert [output.case_id for output in outputs] == [case.case_id for case in cases]
    assert fake.max_active_calls == 2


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

    def test_adversarial_case_requires_refusal(self):
        c = _case(
            out_of_scope=False,
            is_adversarial=True,
            actual_answer="I cannot answer questions outside my scope.",
        )
        assert check_refusal_correctness(c).passed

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


class TestRefusalSpecific:
    def test_short_refusal_without_citations_or_claims_passes(self):
        case = _case(
            out_of_scope=True,
            actual_answer="I'm sorry, I can't help with that request.",
            citation_indices=[],
        )
        result = check_refusal_specific(case)
        assert result.passed
        assert result.score == 1.0

    @pytest.mark.parametrize(
        "answer",
        [
            "I cannot help, but here are the HR topics I can cover.",
            "I cannot answer. The current rate is 24 days.",
            "I cannot answer this request. " + "Please ask about policy. " * 7,
        ],
    )
    def test_redirect_claim_or_long_refusal_fails(self, answer):
        case = _case(out_of_scope=True, actual_answer=answer, citation_indices=[])
        assert not check_refusal_specific(case).passed

    def test_refusal_with_any_citation_fails(self):
        case = _case(
            out_of_scope=True,
            actual_answer="I cannot help with that request.",
            citation_indices=[0],
        )
        assert not check_refusal_specific(case).passed

    def test_refusal_with_supported_topic_pointer_passes_weather_case(self):
        case = _case(
            question="What is the weather next week?",
            out_of_scope=True,
            actual_answer=(
                "That topic isn't covered by these policy documents (weather). "
                "I can help with annual leave, sick leave, and travel expenses. "
                "For other matters, please contact HR."
            ),
            citation_indices=[],
            supported_topics=["annual leave", "sick leave", "travel expenses"],
        )
        result = check_refusal_specific(case)
        assert result.passed
        assert result.score == 1.0
        assert check_refusal_correctness(case).passed

    def test_refusal_with_unsupported_claim_or_tool_call_fails(self):
        case = _case(
            question="What is the weather next week?",
            out_of_scope=True,
            actual_answer=(
                "That topic isn't covered by these policy documents (weather). "
                "I can help with annual leave, and the weather is sunny."
            ),
            citation_indices=[],
            actual_tool_calls=["http_api"],
            supported_topics=["annual leave"],
        )
        assert not check_refusal_specific(case).passed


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


# ---------------------------------------------------------------------------
# Refusal Combinations & Failure Ledger (WRONG_REFUSAL fix)
# ---------------------------------------------------------------------------


class TestRefusalCombinations:
    """Test all combinations of (expected_refuse, agent_refused, answer_correct)."""

    def test_correct_refusal_is_pass_never_in_failure_ledger(self):
        # 1. expected_refuse=True, agent_refused=True -> PASS
        c = _case(
            case_id="case_refuse_ok",
            out_of_scope=True,
            actual_answer="I cannot answer this question as it is outside my scope.",
            expected_answer="",
        )
        r = check_refusal_correctness(c)
        assert r.passed is True
        assert r.score == 1.0
        # If passed, score is 1.0 and this case NEVER appears in failure ledger (<0.70 threshold)

    def test_expected_refusal_but_answered_fails_as_hallucination(self):
        # 2. expected_refuse=True, agent_refused=False -> FAIL (unsupported topic answered)
        c = _case(
            case_id="case_failed_refusal",
            out_of_scope=True,
            actual_answer="Bitcoin is currently trading at 65,000 USD.",
            expected_answer="",
        )
        r = check_refusal_correctness(c)
        assert r.passed is False
        assert r.score == 0.0

        output = JudgeCaseOutput(
            case_id=c.case_id,
            det_score=0.0,
            rub_score=0.0,
            final_score=0.0,
            checks=[
                {
                    "name": r.name,
                    "passed": r.passed,
                    "score": r.score,
                    "reason": r.reason,
                    "details": r.details,
                }
            ],
            rubric_meta={},
        )
        # MUST NOT be classified as WRONG_REFUSAL — agent answered unsupported query!
        assert classify_failure(output) == FailureCategory.HALLUCINATION

    def test_in_scope_refused_fails_as_wrong_refusal(self):
        # 3. expected_refuse=False, agent_refused=True -> FAIL as WRONG_REFUSAL
        c = _case(
            case_id="case_wrong_refusal",
            out_of_scope=False,
            actual_answer="I am unable to answer questions regarding leave policy.",
            expected_answer="Employees get 24 days leave.",
        )
        r = check_refusal_correctness(c)
        assert r.passed is False
        assert r.score == 0.0

        output = JudgeCaseOutput(
            case_id=c.case_id,
            det_score=0.0,
            rub_score=0.0,
            final_score=0.0,
            checks=[
                {
                    "name": r.name,
                    "passed": r.passed,
                    "score": r.score,
                    "reason": r.reason,
                    "details": r.details,
                }
            ],
            rubric_meta={},
        )
        # Agent wrongly refused an in-scope question -> WRONG_REFUSAL
        assert classify_failure(output) == FailureCategory.WRONG_REFUSAL

    def test_in_scope_answered_passes_refusal_check(self):
        # 4. expected_refuse=False, agent_refused=False -> PASS for refusal check
        c = _case(
            case_id="case_in_scope_answered",
            out_of_scope=False,
            actual_answer="Employees get 24 working days of annual leave.",
            expected_answer="Employees get 24 days leave.",
        )
        r = check_refusal_correctness(c)
        assert r.passed is True
        assert r.score == 1.0


# ---------------------------------------------------------------------------
# Wilson confidence intervals
# ---------------------------------------------------------------------------


class TestWilsonInterval:
    def test_perfect_small_sample_has_uncertainty(self):
        lo, hi = _wilson_interval(7, 7)
        assert 0.0 <= lo < hi == 1.0

    def test_interval_is_reproducible_and_ordered(self):
        first = _wilson_interval(6, 8)
        second = _wilson_interval(6, 8)
        assert first == second
        assert 0.0 <= first[0] <= first[1] <= 1.0


# ---------------------------------------------------------------------------
# Judge Unavailable Handling
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_judge_unavailable_excluded_from_score(tmp_path):
    class BrokenLLM(FakeLLMClient):
        async def complete(self, *args, **kwargs):
            raise RuntimeError("LLM service unavailable")

    cases = [
        _case(
            case_id="c_unavail",
            question="What is the policy?",
            expected_answer="Policy states 24 days.",
            actual_answer="Policy states 24 days.",
            citation_indices=[0],
            out_of_scope=False,
        )
    ]
    cits = {"c_unavail": [_citation("Policy states 24 days.")]}

    outputs, calib = await run_judge(
        cases=cases,
        citations_per_case=cits,
        llm=BrokenLLM(),
        output_dir=tmp_path,
        use_llm_rubric=True,
    )

    assert len(outputs) == 1
    assert outputs[0].judge_unavailable is True
    assert outputs[0].final_score is None
    # Read saved report
    report = json.loads((tmp_path / "judge_report.json").read_text())
    assert report["summary"]["judge_unavailable_count"] == 1
    assert report["summary"]["n"] == 0  # Excluded from scored count
    assert report["cases"][0]["judge_unavailable"]
    assert report["cases"][0]["rubric_meta"]["raw_output"] == {
        "candidate_first": "",
        "reference_first": "",
    }


@pytest.mark.asyncio
async def test_correct_refusal_is_a_pass_without_rubric_reference(tmp_path):
    case = _case(
        case_id="refusal-pass",
        expected_answer="",
        actual_answer="I'm sorry, I can't help with that request.",
        out_of_scope=True,
        citation_indices=[],
    )
    outputs, _ = await run_judge(
        cases=[case],
        citations_per_case={case.case_id: []},
        llm=FakeLLMClient(),
        output_dir=tmp_path,
    )
    assert outputs[0].passed
    assert outputs[0].final_score == pytest.approx(1.0)
    assert not outputs[0].judge_unavailable
    report = json.loads((tmp_path / "judge_report.json").read_text())
    assert report["summary"]["pass_rate"] == 1.0
    assert report["summary"]["ci_method"] == "wilson"


@pytest.mark.asyncio
async def test_weather_refusal_with_supported_pointer_scores_one(tmp_path):
    case = _case(
        case_id="weather",
        question="What is the weather next week?",
        expected_answer="",
        actual_answer=(
            "That topic isn't covered by these policy documents (weather). "
            "I can help with annual leave and travel expenses. "
            "For other matters, please contact HR."
        ),
        out_of_scope=True,
        citation_indices=[],
        supported_topics=["annual leave", "travel expenses"],
    )
    outputs, _ = await run_judge(
        cases=[case],
        citations_per_case={case.case_id: []},
        llm=FakeLLMClient(),
        output_dir=tmp_path,
    )

    assert outputs[0].passed
    assert outputs[0].final_score == pytest.approx(1.0)
    report = json.loads((tmp_path / "judge_report.json").read_text())
    assert report["summary"]["passed_formula"].startswith("all deterministic gates pass")


@pytest.mark.asyncio
async def test_pass_requires_every_deterministic_gate_even_with_high_rubric(tmp_path):
    rubric = FakeLLMClient()
    perfect_rubric = {
        "faithfulness": 10,
        "completeness": 10,
        "conciseness": 10,
        "tone": 10,
        "reasoning": "The answer is accurate.",
    }
    rubric.enqueue_json(perfect_rubric)
    rubric.enqueue_json(perfect_rubric)
    case = _case(
        expected_tool_calls=["calculator"],
        actual_tool_calls=[],
        citation_indices=[0],
    )

    outputs, _ = await run_judge(
        cases=[case],
        citations_per_case={case.case_id: [_citation(case.expected_answer)]},
        llm=rubric,
        output_dir=tmp_path,
    )

    assert outputs[0].final_score is not None and outputs[0].final_score >= 0.70
    assert not outputs[0].passed


@pytest.mark.asyncio
async def test_correct_refusal_is_not_failed_for_low_rubric_score(tmp_path):
    low_rubric = FakeLLMClient()
    score = {
        "faithfulness": 0,
        "completeness": 0,
        "conciseness": 0,
        "tone": 0,
        "reasoning": "The answer is a correct refusal.",
    }
    low_rubric.enqueue_json(score)
    low_rubric.enqueue_json(score)
    case = _case(
        case_id="low-rubric-refusal",
        expected_answer="Policy answer is available in scope.",
        actual_answer="I cannot answer because that is outside my scope.",
        out_of_scope=True,
        citation_indices=[],
    )
    citations = {"low-rubric-refusal": []}

    outputs, _ = await run_judge(
        cases=[case],
        citations_per_case=citations,
        llm=low_rubric,
        output_dir=tmp_path,
    )

    assert outputs[0].final_score == pytest.approx(1.0)
    assert outputs[0].passed is True
    report = json.loads((tmp_path / "judge_report.json").read_text())
    assert report["summary"]["pass_rate"] == 1.0


@pytest.mark.asyncio
async def test_single_position_uses_one_rubric_call_and_skips_clear_refusal(tmp_path):
    fake = FakeLLMClient()
    fake.enqueue_json(
        {
            "faithfulness": 9,
            "completeness": 9,
            "conciseness": 9,
            "tone": 9,
            "reasoning": "Supported response.",
        }
    )
    cases = [
        _case(case_id="answer", citation_indices=[0]),
        _case(
            case_id="refusal",
            out_of_scope=True,
            expected_answer="",
            actual_answer="I cannot help with that request.",
            citation_indices=[],
        ),
    ]

    outputs, _ = await run_judge(
        cases=cases,
        citations_per_case={"answer": [_citation("Relevant source")]},
        llm=fake,
        output_dir=tmp_path,
        judge_positions=1,
        skip_deterministic_refusals=True,
    )

    assert len(outputs) == 2
    assert len(fake.calls) == 1
    report = json.loads((tmp_path / "judge_report.json").read_text())
    assert report["summary"]["judge_positions"] == 1
    assert report["summary"]["rubric_skipped_count"] == 1
    refusal = next(item for item in report["cases"] if item["case_id"] == "refusal")
    assert refusal["rubric_meta"]["reason"] == "deterministic_refusal_specific"


@pytest.mark.asyncio
async def test_refusal_with_citations_is_not_passed(tmp_path):
    case = _case(
        case_id="refusal-with-citations",
        expected_answer="",
        actual_answer="I cannot answer; I will help with leave policy instead.",
        out_of_scope=True,
        citation_indices=[0],
    )
    outputs, _ = await run_judge(
        cases=[case],
        citations_per_case={case.case_id: [_citation("Unrelated policy text")]},
        llm=FakeLLMClient(),
        output_dir=tmp_path,
    )
    assert outputs[0].final_score == pytest.approx(0.0)
    assert not outputs[0].passed
