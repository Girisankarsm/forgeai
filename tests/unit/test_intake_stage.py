"""Unit tests for the Intake Interviewer stage."""

from pathlib import Path

import pytest

from forgeai.core.models import Requirements
from forgeai.ingest.loaders import LoadedDocument
from forgeai.llm.fake import FakeLLMClient
from forgeai.settings import Settings
from forgeai.stages.intake import IntakeInput, IntakeInterviewerStage


@pytest.mark.asyncio
async def test_intake_propagates_model_failure_instead_of_inventing_requirements(tmp_path: Path):
    class BrokenLLM(FakeLLMClient):
        async def complete(self, *args, **kwargs):
            raise RuntimeError("model unavailable")

    with pytest.raises(RuntimeError, match="Intake failed"):
        await IntakeInterviewerStage().run(
            IntakeInput(brief="A policy assistant."),
            run_dir=tmp_path,
            client=BrokenLLM(),
            settings=Settings(max_retries=0),
        )

    assert not (tmp_path / "requirements.json").exists()


@pytest.mark.asyncio
async def test_intake_stage_auto_mode(tmp_path: Path):
    stage = IntakeInterviewerStage()
    fake_llm = FakeLLMClient()
    settings = Settings()

    # Model returns structured intake output
    fake_llm.enqueue_json(
        {
            "questions": [
                {
                    "id": "q1",
                    "question": "What is the primary user audience?",
                    "default_assumption": "Technical engineers",
                },
                {
                    "id": "q2",
                    "question": "Should the agent handle refunds directly?",
                    "default_assumption": "Refuse and direct to billing team",
                },
            ],
            "inferred_scope": "Customer assistance for product inquiries",
            "inferred_audience": "Technical engineers",
            "inferred_tone": "Precise and direct",
            "candidate_must_answer": [
                "Product specifications",
                "Installation",
                "out-of-scope inquiries",
                "anything the policies don't cover",
            ],
            "candidate_must_refuse": ["Refund processing", "out-of-scope inquiries"],
        }
    )

    docs = [
        LoadedDocument(
            filename="specs.txt",
            content="# Installation Guide\nSteps to install the sensor.",
            doc_type="txt",
            size_bytes=100,
        )
    ]

    inp = IntakeInput(
        brief="An assistant helping engineers install and troubleshoot sensors.",
        documents=docs,
        auto_mode=True,
    )

    out = await stage.run(inp, run_dir=tmp_path, client=fake_llm, settings=settings)

    assert isinstance(out.requirements, Requirements)
    assert out.requirements.scope == "Customer assistance for product inquiries"
    assert "Product specifications" in out.requirements.must_answer_topics
    assert "out-of-scope inquiries" not in out.requirements.must_answer_topics
    assert "anything the policies don't cover" not in out.requirements.must_answer_topics
    assert out.requirements.must_refuse_topics == ["Refund processing"]
    assert len(out.assumptions_applied) == 2
    assert "Technical engineers" in out.assumptions_applied[0]

    # Check persistence
    assert (tmp_path / "requirements.json").exists()
    assert (tmp_path / "requirements.md").exists()


@pytest.mark.asyncio
async def test_intake_stage_resume_from_disk(tmp_path: Path):
    stage = IntakeInterviewerStage()
    fake_llm = FakeLLMClient()
    settings = Settings()

    # Pre-populate requirements.json
    req = Requirements(
        scope="Pre-existing run",
        audience="Admins",
        tone="Brief",
        must_answer_topics=["Topic A"],
        must_refuse_topics=["Topic B"],
    )
    (tmp_path / "requirements.json").write_text(req.model_dump_json())

    inp = IntakeInput(brief="New brief that should be ignored due to resume")
    out = await stage.run(inp, run_dir=tmp_path, client=fake_llm, settings=settings)

    # Should have resumed and returned cached requirements without consuming fake LLM
    assert out.requirements.scope == "Pre-existing run"
    assert len(fake_llm.calls) == 0
