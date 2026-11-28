"""Tests for the M7 Critic + Optimizer sub-system."""

from __future__ import annotations

from dataclasses import replace

import pytest

from forgeai.core.models import (
    AgentDefinition,
    FailureCategory,
    PatchOperation,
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
        refusal_policy="Refuse off-topic queries.",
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
        refusal_patch = next(
            patch for patch in patches if patch.op == "tighten_refusal_policy"
        )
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
        patch = PatchOperation(
            op="tighten_refusal_policy", path="refusal_policy", value="Never answer off-topic."
        )
        new = apply_patches(agent, [patch])
        assert new.refusal_policy == "Never answer off-topic."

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
    assert (tmp_path / "optimizer_changelog.json").exists()
    assert (tmp_path / "agent_v1.json").exists()
    assert (tmp_path / "agent_final.json").exists()


@pytest.mark.asyncio
async def test_optimizer_rolls_back_candidate_when_score_regresses(tmp_path):
    import json

    original_agent = _agent()
    case = JudgeCaseInput(
        case_id="c1",
        question="What is leave entitlement?",
        expected_answer="Employees receive 24 working days of annual leave.",
        actual_answer="I do not know.",
        citation_indices=[],
    )
    citations = {"c1": []}

    async def evaluate(candidate):
        worsened = replace(case, citation_indices=[99])
        return [worsened], {"c1": []}

    best, changelog = await run_optimizer(
        agent=original_agent,
        cases=[case],
        citations_per_case=citations,
        llm=FakeLLMClient(),
        output_dir=tmp_path,
        use_llm_rubric=False,
        agent_evaluator=evaluate,
    )

    assert len(changelog) == 1
    assert not changelog[0].kept
    assert changelog[0].score_after < changelog[0].score_before
    assert "restored" in changelog[0].rollback_reason.lower()
    assert best.iteration == 0
    assert best.model_dump() == original_agent.model_dump()
    final_definition = json.loads((tmp_path / "agent_final.json").read_text())
    assert final_definition["iteration"] == 0
    assert final_definition == json.loads(original_agent.model_dump_json())
    report = json.loads((tmp_path / "judge_report.json").read_text())
    assert report["cases"][0]["case_id"] == "c1"
