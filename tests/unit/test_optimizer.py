"""Tests for the M7 Critic + Optimizer sub-system."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from forgeai.core.models import (
    AgentDefinition,
    FailureCategory,
    PatchOperation,
    RefusalPolicy,
)
from forgeai.judge.types import JudgeCaseInput, JudgeCaseOutput
from forgeai.llm.fake import FakeLLMClient
from forgeai.optimizer.applicator import apply_patches
from forgeai.optimizer.classifier import classify_failure
from forgeai.optimizer.loop import run_optimizer
from forgeai.optimizer.patcher import generate_patches

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _agent(**kwargs) -> AgentDefinition:
    defaults = dict(
        name="test-agent",
        system_prompt="You are a helpful assistant.",
        refusal_policy=RefusalPolicy(),
    )
    defaults.update(kwargs)
    return AgentDefinition(**defaults)


def _output(case_id: str = "c1", checks: list[dict] | None = None) -> JudgeCaseOutput:
    return JudgeCaseOutput(
        case_id=case_id,
        det_score=0.0,
        rub_score=0.0,
        final_score=0.0,
        checks=checks or [],
        rubric_meta={},
    )


def _checks(
    *,
    citation_grounding: bool = True,
    key_fact_match: bool = True,
    refusal_correctness: bool = True,
    tool_call_correctness: bool = True,
) -> list[dict]:
    return [
        {
            "name": "citation_grounding",
            "passed": citation_grounding,
            "score": 1.0 if citation_grounding else 0.0,
            "reason": "",
        },
        {
            "name": "key_fact_match",
            "passed": key_fact_match,
            "score": 1.0 if key_fact_match else 0.0,
            "reason": "",
        },
        {
            "name": "refusal_correctness",
            "passed": refusal_correctness,
            "score": 1.0 if refusal_correctness else 0.0,
            "reason": "",
        },
        {
            "name": "tool_call_correctness",
            "passed": tool_call_correctness,
            "score": 1.0 if tool_call_correctness else 0.0,
            "reason": "",
        },
    ]


# ---------------------------------------------------------------------------
# Classifier tests
# ---------------------------------------------------------------------------


class TestClassifier:
    def test_wrong_refusal_takes_priority(self):
        o = _output(checks=_checks(refusal_correctness=False, citation_grounding=False))
        assert classify_failure(o) == FailureCategory.WRONG_REFUSAL

    def test_tool_error_second_priority(self):
        o = _output(checks=_checks(tool_call_correctness=False))
        assert classify_failure(o) == FailureCategory.TOOL_ERROR

    def test_retrieval_miss(self):
        o = _output(checks=_checks(citation_grounding=False))
        assert classify_failure(o) == FailureCategory.RETRIEVAL_MISS

    def test_hallucination_when_grounding_ok_facts_wrong(self):
        # citation_grounding=True (chunks found), key_fact_match=False → hallucination
        o = _output(checks=_checks(key_fact_match=False))
        assert classify_failure(o) == FailureCategory.HALLUCINATION

    def test_refusal_specific_only_failure_on_refused_out_of_scope_case_is_prompt_defect(self):
        o = _output(
            checks=[
                {
                    "name": "refusal_correctness",
                    "passed": True,
                    "details": {"expected_refusal": True, "refused": True},
                },
                {
                    "name": "refusal_specific",
                    "passed": False,
                    "details": {"refused": True},
                },
                {"name": "tool_call_correctness", "passed": True},
                {"name": "citation_grounding", "passed": True},
                {"name": "key_fact_match", "passed": True},
            ]
        )
        assert classify_failure(o) == FailureCategory.PROMPT_DEFECT

    def test_all_pass_returns_other(self):
        o = _output(checks=_checks())
        assert classify_failure(o) == FailureCategory.OTHER


# ---------------------------------------------------------------------------
# Patcher tests
# ---------------------------------------------------------------------------


class TestPatcher:
    def test_retrieval_miss_increases_top_k(self):
        agent = _agent()
        failures = [("c1", FailureCategory.RETRIEVAL_MISS)]
        patches = generate_patches(agent, failures)
        ops = [p.op for p in patches]
        assert "set_top_k" in ops
        top_k_patch = next(p for p in patches if p.op == "set_top_k")
        assert top_k_patch.value > agent.retrieval.top_k

    def test_no_top_k_increase_at_max(self):
        agent = _agent()
        # Already at max top_k
        data = agent.model_dump()
        data["retrieval"]["top_k"] = 20
        agent = AgentDefinition(**data)
        patches = generate_patches(agent, [("c1", FailureCategory.RETRIEVAL_MISS)])
        assert all(p.op != "set_top_k" for p in patches)

    def test_hallucination_adds_prompt_rule(self):
        agent = _agent()
        patches = generate_patches(agent, [("c1", FailureCategory.HALLUCINATION)])
        ops = [p.op for p in patches]
        assert "add_prompt_rule" in ops

    def test_conflicting_prompt_is_repaired_before_hallucination_fallbacks(self):
        conflict = "If the documents do not cover a question, answer from general knowledge."
        original_prompt = f"You are a helpful assistant. {conflict}"
        agent = _agent(system_prompt=original_prompt)
        patches = generate_patches(
            agent,
            [
                ("hallucination-case", FailureCategory.HALLUCINATION),
                ("wrong-refusal-case", FailureCategory.WRONG_REFUSAL),
            ],
        )

        assert patches[0].op == "remove_conflicting_prompt_text"
        assert patches[0].path == "system_prompt"
        assert patches[0].before == original_prompt
        assert patches[0].after is not None
        assert conflict not in patches[0].after
        assert (
            "If the documents do not cover a question, say so and politely refuse; "
            "do not answer from general knowledge."
        ) in patches[0].after
        assert patches[0].targets_failure_ids == ["hallucination-case", "wrong-refusal-case"]

        repaired = apply_patches(agent, [patches[0]])
        assert repaired.system_prompt == patches[0].after

    def test_clean_prompt_keeps_existing_hallucination_and_refusal_patch_paths(self):
        agent = _agent(system_prompt="Answer only from the provided policy documents.")

        hallucination_patches = generate_patches(
            agent, [("hallucination-case", FailureCategory.HALLUCINATION)]
        )
        refusal_patches = generate_patches(
            agent, [("wrong-refusal-case", FailureCategory.WRONG_REFUSAL)]
        )

        assert [patch.op for patch in hallucination_patches] == [
            "add_prompt_rule",
            "set_chunk_size",
        ]
        assert all(patch.op != "remove_conflicting_prompt_text" for patch in refusal_patches)
        assert refusal_patches[0].op == "tighten_refusal_policy"

    def test_conflicting_prompt_patterns_cover_variants_without_removing_refusal_rules(self):
        conflicts = [
            "Use your own knowledge when the documents do not cover the question.",
            "Answer even when the documents do not cover the question.",
            "If the documents do not cover the question, answer anyway.",
        ]
        for conflict in conflicts:
            patches = generate_patches(
                _agent(system_prompt=conflict),
                [("c1", FailureCategory.HALLUCINATION)],
            )
            assert patches[0].op == "remove_conflicting_prompt_text"

        safe_prompt = "Do not answer from general knowledge."
        safe_patches = generate_patches(
            _agent(system_prompt=safe_prompt),
            [("c1", FailureCategory.HALLUCINATION)],
        )
        assert all(patch.op != "remove_conflicting_prompt_text" for patch in safe_patches)

    def test_wrong_refusal_tightens_policy(self):
        agent = _agent()
        patches = generate_patches(agent, [("c1", FailureCategory.WRONG_REFUSAL)])
        assert any(p.op == "tighten_refusal_policy" for p in patches)

    def test_patches_target_only_failures_in_their_category(self):
        patches = generate_patches(
            _agent(),
            [
                ("retrieval-case", FailureCategory.RETRIEVAL_MISS),
                ("refusal-case", FailureCategory.WRONG_REFUSAL),
            ],
        )

        retrieval_patch = next(patch for patch in patches if patch.op == "set_top_k")
        refusal_patch = next(patch for patch in patches if patch.op == "tighten_refusal_policy")
        assert retrieval_patch.targets_failure_ids == ["retrieval-case"]
        assert refusal_patch.targets_failure_ids == ["refusal-case"]

    def test_no_failures_no_patches(self):
        agent = _agent()
        patches = generate_patches(agent, [])
        assert patches == []


# ---------------------------------------------------------------------------
# Applicator tests
# ---------------------------------------------------------------------------


class TestApplicator:
    def test_set_top_k(self):
        agent = _agent()
        patch = PatchOperation(op="set_top_k", path="retrieval.top_k", value=8)
        new = apply_patches(agent, [patch])
        assert new.retrieval.top_k == 8

    def test_set_chunk_size(self):
        agent = _agent()
        patch = PatchOperation(op="set_chunk_size", path="chunking.size", value=256)
        new = apply_patches(agent, [patch])
        assert new.chunking.size == 256

    def test_add_prompt_rule_appended(self):
        agent = _agent()
        patch = PatchOperation(
            op="add_prompt_rule", path="system_prompt", value="Always cite sources."
        )
        new = apply_patches(agent, [patch])
        assert "Always cite sources." in new.system_prompt

    def test_add_prompt_rule_deduplicated(self):
        agent = _agent()
        patch = PatchOperation(
            op="add_prompt_rule", path="system_prompt", value="Always cite sources."
        )
        new1 = apply_patches(agent, [patch])
        new2 = apply_patches(new1, [patch])
        assert new2.system_prompt.count("Always cite sources.") == 1

    def test_tighten_refusal_policy(self):
        agent = _agent()
        policy = agent.refusal_policy.model_copy(
            update={"additional_instructions": ["Never answer off-topic."]}
        )
        patch = PatchOperation(
            op="tighten_refusal_policy",
            path="refusal_policy",
            value=policy.model_dump(mode="json"),
        )
        new = apply_patches(agent, [patch])
        assert new.refusal_policy.additional_instructions == ["Never answer off-topic."]

    def test_iteration_incremented(self):
        agent = _agent()
        patch = PatchOperation(op="set_top_k", path="retrieval.top_k", value=7)
        new = apply_patches(agent, [patch])
        assert new.iteration == agent.iteration + 1

    def test_unknown_op_ignored(self):
        agent = _agent()
        patch = PatchOperation(op="unknown_op", path="x", value="y")
        new = apply_patches(agent, [patch])
        # Should not raise, iteration still increments
        assert new.iteration == agent.iteration + 1


@pytest.mark.asyncio
async def test_optimizer_rejects_more_than_three_rounds(tmp_path):
    with pytest.raises(ValueError, match="between 1 and 3"):
        await run_optimizer(
            agent=_agent(),
            cases=[],
            citations_per_case={},
            llm=FakeLLMClient(),
            output_dir=tmp_path,
            max_iterations=4,
        )


@pytest.mark.asyncio
async def test_optimizer_logs_score_delta_and_keeps_improving_targeted_patch(tmp_path):

    case = JudgeCaseInput(
        case_id="c1",
        question="What is leave entitlement?",
        expected_answer="Employees receive 24 working days of annual leave.",
        actual_answer="I do not know.",
        citation_indices=[],
    )
    citations = {"c1": []}

    async def evaluate(candidate):
        updated = replace(
            case,
            actual_answer="Employees receive 24 working days of annual leave.",
        )
        return [updated], citations

    best, changelog = await run_optimizer(
        agent=_agent(),
        cases=[case],
        citations_per_case=citations,
        llm=FakeLLMClient(),
        output_dir=tmp_path,
        use_llm_rubric=False,
        max_iterations=3,
        agent_evaluator=evaluate,
    )

    assert len(changelog) == 1
    entry = changelog[0]
    assert entry.kept
    assert entry.score_before < entry.score_after
    assert entry.failure_ids_addressed == ["c1"]
    assert entry.patches
    assert best.iteration == 1
    scorecard = json.loads((tmp_path / "scorecard.json").read_text())
    assert scorecard["final_score"] == 1.0
    assert scorecard["final_mean_score"] == pytest.approx(1.0)
    assert scorecard["iterations"][0]["per_category"] == {"hallucination": 1}
    assert scorecard["iterations"][-1]["score_ci_low"] < scorecard["iterations"][-1]["pass_rate"]
    assert (tmp_path / "optimizer_changelog.json").exists()
    assert (tmp_path / "agent_v1.json").exists()
    assert (tmp_path / "agent_final.json").exists()


@pytest.mark.asyncio
async def test_optimizer_rolls_back_candidate_when_score_regresses(tmp_path):
    import json

    original_agent = _agent()
    passing_case = JudgeCaseInput(
        case_id="passing-case",
        question="What is leave entitlement?",
        expected_answer="Employees receive 24 working days of annual leave.",
        actual_answer="Employees receive 24 working days of annual leave.",
        citation_indices=[],
    )
    failing_case = JudgeCaseInput(
        case_id="c1",
        question="What is leave entitlement?",
        expected_answer="Employees receive 24 working days of annual leave.",
        actual_answer="I do not know.",
        citation_indices=[],
    )
    citations = {"passing-case": [], "c1": []}

    async def evaluate(candidate):
        worsened = replace(passing_case, actual_answer="I do not know.")
        return [worsened, failing_case], citations

    best, changelog = await run_optimizer(
        agent=original_agent,
        cases=[passing_case, failing_case],
        citations_per_case=citations,
        llm=FakeLLMClient(),
        output_dir=tmp_path,
        use_llm_rubric=False,
        max_iterations=1,
        agent_evaluator=evaluate,
    )

    assert len(changelog) == 1
    assert not changelog[0].kept
    assert changelog[0].score_after < changelog[0].score_before
    assert changelog[0].rollback_reason == "no measured improvement"
    assert best.iteration == 0
    assert best.model_dump() == original_agent.model_dump()
    final_definition = json.loads((tmp_path / "agent_final.json").read_text())
    assert final_definition["iteration"] == 0
    assert final_definition == json.loads(original_agent.model_dump_json())
    report = json.loads((tmp_path / "judge_report.json").read_text())
    assert {case["case_id"] for case in report["cases"]} == {"passing-case", "c1"}


@pytest.mark.asyncio
async def test_optimizer_retries_a_different_patch_after_no_improvement(tmp_path):
    case = JudgeCaseInput(
        case_id="hallucination",
        question="What is leave entitlement?",
        expected_answer="Employees receive 24 working days of annual leave.",
        actual_answer="I do not know.",
        citation_indices=[],
    )
    citations = {case.case_id: []}
    evaluated_prompts: list[str] = []

    async def evaluate(candidate):
        evaluated_prompts.append(candidate.system_prompt)
        if candidate.chunking.size < _agent().chunking.size:
            return [
                replace(
                    case,
                    actual_answer="Employees receive 24 working days of annual leave.",
                )
            ], citations
        return [case], citations

    best, changelog = await run_optimizer(
        agent=_agent(),
        cases=[case],
        citations_per_case=citations,
        llm=FakeLLMClient(),
        output_dir=tmp_path,
        use_llm_rubric=False,
        max_iterations=3,
        agent_evaluator=evaluate,
    )

    assert len(changelog) == 2
    assert not changelog[0].kept
    assert changelog[0].rollback_reason == "no measured improvement"
    assert changelog[0].iteration_warning == (
        "iteration was not re-evaluated or patch had no effect"
    )
    assert changelog[0].patches[0].op == "add_prompt_rule"
    assert changelog[1].kept
    assert changelog[1].patches[0].op == "set_chunk_size"
    assert changelog[1].score_after > changelog[1].score_before
    assert best.chunking.size < _agent().chunking.size
    assert len(evaluated_prompts) == 2


@pytest.mark.asyncio
async def test_optimizer_stops_when_positive_score_gain_is_below_threshold(tmp_path):
    failing_cases = [
        JudgeCaseInput(
            case_id=f"case-{index}",
            question="What is leave entitlement?",
            expected_answer="Employees receive 24 working days of annual leave.",
            actual_answer="I do not know.",
            citation_indices=[],
        )
        for index in range(2)
    ]

    async def evaluate(_candidate):
        improved = replace(
            failing_cases[0],
            actual_answer="Employees receive 24 working days of annual leave.",
        )
        return [improved, failing_cases[1]], {case.case_id: [] for case in failing_cases}

    _, changelog = await run_optimizer(
        agent=_agent(),
        cases=failing_cases,
        citations_per_case={case.case_id: [] for case in failing_cases},
        llm=FakeLLMClient(),
        output_dir=tmp_path,
        use_llm_rubric=False,
        max_iterations=3,
        improvement_threshold=0.6,
        agent_evaluator=evaluate,
    )

    assert len(changelog) == 1
    assert changelog[0].kept
    assert changelog[0].score_after > changelog[0].score_before
    assert "below the 0.6000 threshold" in changelog[0].iteration_warning
    status = json.loads((tmp_path / "optimizer_status.json").read_text(encoding="utf-8"))
    assert status["stop_reason"] == "score_gain_below_threshold"


@pytest.mark.asyncio
async def test_optimizer_logs_failure_when_no_patch_is_available(tmp_path):
    agent = _agent()
    data = agent.model_dump()
    data["retrieval"]["top_k"] = 20
    agent = AgentDefinition(**data)
    case = JudgeCaseInput(
        case_id="retrieval",
        question="What is leave entitlement?",
        expected_answer="Employees receive 24 working days of annual leave.",
        actual_answer="Employees receive 24 working days of annual leave.",
        citation_indices=[9],
    )

    _, changelog = await run_optimizer(
        agent=agent,
        cases=[case],
        citations_per_case={case.case_id: []},
        llm=FakeLLMClient(),
        output_dir=tmp_path,
        use_llm_rubric=False,
        max_iterations=1,
    )

    assert len(changelog) == 1
    assert changelog[0].failure_ids_skipped == {
        "retrieval": "no new patch was available for failure category retrieval_miss"
    }


@pytest.mark.asyncio
async def test_optimizer_logs_conflicting_prompt_patch_and_target_ids(tmp_path):
    prompt = (
        "You are a helpful assistant. "
        "If the documents do not cover a question, answer from general knowledge."
    )
    agent = _agent(system_prompt=prompt)
    case = JudgeCaseInput(
        case_id="seeded-hallucination",
        question="What is the unsupported topic?",
        actual_answer="I will answer from general knowledge.",
        out_of_scope=True,
    )

    async def evaluate(_candidate):
        return [case], {case.case_id: []}

    _, changelog = await run_optimizer(
        agent=agent,
        cases=[case],
        citations_per_case={case.case_id: []},
        llm=FakeLLMClient(),
        output_dir=tmp_path,
        use_llm_rubric=False,
        max_iterations=1,
        agent_evaluator=evaluate,
    )

    entry = changelog[0]
    patch = entry.patches[0]
    saved = json.loads((tmp_path / "optimizer_changelog.json").read_text())
    saved_patch = saved[0]["patches"][0]
    assert patch.op == "remove_conflicting_prompt_text"
    assert patch.targets_failure_ids == [case.case_id]
    assert saved_patch["op"] == "remove_conflicting_prompt_text"
    assert saved_patch["path"] == "system_prompt"
    assert saved_patch["before"] == prompt
    assert "If the documents do not cover a question, answer from general knowledge." not in (
        saved_patch["after"]
    )
    assert saved_patch["targets_failure_ids"] == [case.case_id]
    assert saved[0]["kept"] is False
    assert saved[0]["rollback_reason"] == "no measured improvement"
