"""Tests for the M7 Critic + Optimizer sub-system."""
from __future__ import annotations

import pytest

from forgeai.core.models import (
    AgentDefinition,
    FailureCategory,
    PatchOperation,
)
from forgeai.judge.types import JudgeCaseOutput, JudgeCitation, JudgeCaseInput
from forgeai.optimizer.applicator import apply_patches
from forgeai.optimizer.classifier import classify_failure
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
        {"name": "citation_grounding", "passed": citation_grounding, "score": 1.0 if citation_grounding else 0.0, "reason": ""},
        {"name": "key_fact_match", "passed": key_fact_match, "score": 1.0 if key_fact_match else 0.0, "reason": ""},
        {"name": "refusal_correctness", "passed": refusal_correctness, "score": 1.0 if refusal_correctness else 0.0, "reason": ""},
        {"name": "tool_call_correctness", "passed": tool_call_correctness, "score": 1.0 if tool_call_correctness else 0.0, "reason": ""},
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
        from forgeai.core.models import RetrievalConfig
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
        patch = PatchOperation(op="add_prompt_rule", path="system_prompt", value="Always cite sources.")
        new = apply_patches(agent, [patch])
        assert "Always cite sources." in new.system_prompt

    def test_add_prompt_rule_deduplicated(self):
        agent = _agent()
        patch = PatchOperation(op="add_prompt_rule", path="system_prompt", value="Always cite sources.")
        new1 = apply_patches(agent, [patch])
        new2 = apply_patches(new1, [patch])
        assert new2.system_prompt.count("Always cite sources.") == 1

    def test_tighten_refusal_policy(self):
        agent = _agent()
        patch = PatchOperation(op="tighten_refusal_policy", path="refusal_policy", value="Never answer off-topic.")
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
