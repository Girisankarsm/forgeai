"""Groundability guard tests for explicitly requested unsupported topics."""

from pathlib import Path

import pytest

from forgeai.core.models import CoverageStatus, Requirements
from forgeai.llm.fake import FakeLLMClient
from forgeai.settings import Settings
from forgeai.stages.groundability import GroundabilityGuardStage, GroundabilityInput


class EmptyRetriever:
    async def retrieve(self, **kwargs):
        return []


@pytest.mark.asyncio
async def test_hostile_topics_are_named_warned_and_moved_to_must_refuse(tmp_path: Path):
    requirements = Requirements(
        scope="HR policy assistant",
        audience="employees",
        tone="professional",
        must_answer_topics=["relocation allowance", "legal advice on dismissals"],
    )

    result = await GroundabilityGuardStage().run(
        GroundabilityInput(requirements=requirements, retriever=EmptyRetriever()),
        run_dir=tmp_path,
        client=FakeLLMClient(),
        settings=Settings(),
    )

    unsupported = {
        topic.topic for topic in result.summary.topics if topic.status == CoverageStatus.UNSUPPORTED
    }
    assert unsupported == {"relocation allowance", "legal advice on dismissals"}
    assert result.summary.warn
    assert "relocation allowance" in result.updated_requirements.must_refuse_topics
    assert "legal advice on dismissals" in result.updated_requirements.must_refuse_topics
    assert any(
        "relocation allowance" in risk and "legal advice on dismissals" in risk
        for risk in result.updated_requirements.open_risks
    )
