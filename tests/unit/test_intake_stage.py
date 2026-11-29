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
async def test_intake_stage_interview_callback_refines_requirements(tmp_path: Path):
    fake_llm = FakeLLMClient()
    initial_output = {
        "questions": [
            {
                "id": "audience",
                "question": "Who will use the HR assistant?",
                "default_assumption": "HR staff",
            },
            {
                "id": "tone",
                "question": "What tone should responses use?",
                "default_assumption": "Formal",
            },
        ],
        "inferred_scope": "HR policy assistance",
        "inferred_audience": "HR staff",
        "inferred_tone": "Formal",
        "candidate_must_answer": ["Leave policy"],
        "candidate_must_refuse": [],
    }
    refined_output = {
        **initial_output,
        "inferred_audience": "Northwind Maritime shore staff",
        "inferred_tone": "Clear and friendly",
    }
    fake_llm.enqueue_json(initial_output)
    fake_llm.enqueue_json(refined_output)
    answers: dict[str, str] = {}

    def answer_questions(questions):
        answers.update(
            {
                "audience": "The intended audience is Northwind Maritime shore staff.",
                "tone": "Use a clear and friendly tone.",
            }
        )
        return answers

    out = await IntakeInterviewerStage().run(
        IntakeInput(
            brief="An assistant that answers HR policy questions.",
            auto_mode=False,
            answer_callback=answer_questions,
        ),
        run_dir=tmp_path,
        client=fake_llm,
        settings=Settings(),
    )

    assert len(fake_llm.calls) == 2
    assert "Northwind Maritime shore staff" in fake_llm.calls[1]["messages"][-1]["content"]
    assert out.requirements.audience == "Northwind Maritime shore staff"
    assert out.requirements.tone == "Clear and friendly"
    assert out.assumptions_applied == [
        "User clarification: The intended audience is Northwind Maritime shore staff.",
        "User clarification: Use a clear and friendly tone.",
    ]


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
