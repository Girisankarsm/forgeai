"""Unit tests for domain models."""

from datetime import datetime

import pytest
from pydantic import ValidationError

from forgeai.core.models import (
    AgentDefinition,
    ChunkingConfig,
    CoverageStatus,
    EvalCase,
    Requirements,
    RetrievalConfig,
    RunState,
    Scorecard,
    TopicCoverage,
)


def test_requirements_roundtrip():
    r = Requirements(
        scope="HR policy assistant",
        audience="employees",
        tone="professional",
        must_answer_topics=["vacation", "benefits"],
        must_refuse_topics=["legal advice"],
        assumptions=["docs are up to date"],
        open_risks=["docs may be outdated"],
    )
    assert r == Requirements.model_validate(r.model_dump())


def test_requirements_frozen():
    r = Requirements(scope="x", audience="y", tone="z")
    with pytest.raises(ValidationError):
        r.scope = "new"  # type: ignore[misc]


def test_agent_definition_roundtrip():
    ad = AgentDefinition(
        name="HR Bot",
        created_at=datetime(2024, 1, 1),
        system_prompt="You are an HR assistant.",
        chunking=ChunkingConfig(size=256, overlap=32),
        retrieval=RetrievalConfig(top_k=3, hybrid_alpha=0.6),
    )
    json_str = ad.model_dump_json()
    ad2 = AgentDefinition.model_validate_json(json_str)
    assert ad == ad2


def test_agent_definition_frozen():
    ad = AgentDefinition(name="X", system_prompt="Y")
    with pytest.raises(ValidationError):
        ad.name = "Z"  # type: ignore[misc]


def test_chunking_config_bounds():
    with pytest.raises(ValidationError):
        ChunkingConfig(size=10)  # below min 64
    with pytest.raises(ValidationError):
        ChunkingConfig(size=99999)  # above max 4096


def test_retrieval_config_alpha_bounds():
    with pytest.raises(ValidationError):
        RetrievalConfig(hybrid_alpha=1.5)
    RetrievalConfig(hybrid_alpha=0.0)
    RetrievalConfig(hybrid_alpha=1.0)


def test_eval_case_defaults():
    ec = EvalCase(id="q1", question="What is PTO?")
    assert not ec.is_out_of_scope
    assert not ec.is_adversarial
    assert ec.key_facts == []


def test_topic_coverage_status_enum():
    tc = TopicCoverage(topic="vacation", status=CoverageStatus.SUPPORTED, retrieval_score=0.9)
    assert tc.status == CoverageStatus.SUPPORTED
    dump = tc.model_dump()
    assert dump["status"] == "SUPPORTED"


def test_scorecard_roundtrip():
    sc = Scorecard(run_id="run-1", final_score=0.85)
    assert Scorecard.model_validate(sc.model_dump()) == sc


def test_legacy_refusal_text_loads_as_structured_policy():
    agent = AgentDefinition(
        name="legacy-agent",
        system_prompt="",
        refusal_policy="Refuse off-topic.",
    )
    assert agent.refusal_policy.decline_template == (
        "That isn't covered by these policy documents. Please contact HR."
    )


def test_run_state_initial():
    rs = RunState(run_id="r1")
    assert rs.stages == []
    assert rs.total_prompt_tokens == 0
    assert not rs.blocked
