"""Unit tests for the Intake Interviewer stage."""

import csv
import json
from pathlib import Path

import pytest

from forgeai.core.models import Requirements
from forgeai.ingest.loaders import LoadedDocument
from forgeai.llm.fake import FakeLLMClient
from forgeai.settings import Settings
from forgeai.stages.intake import (
    MAX_DOCS_SUMMARY_CHARS,
    IntakeInput,
    IntakeInterviewerStage,
    IntakeQuestion,
    apply_answers,
    build_docs_summary,
    generate_questions,
)


def _questions(*, count: int = 1) -> dict[str, object]:
    return {
        "questions": [
            {
                "id": f"q{index}",
                "question": f"Clarify requirement {index}?",
                "why": f"Requirement {index} is unclear.",
                "default": f"Default answer {index}",
            }
            for index in range(1, count + 1)
        ]
    }


def _requirements(**updates: object) -> dict[str, object]:
    return {
        "scope": "A useful assistant for the requested topic.",
        "audience": "Employees",
        "tone": "Clear and friendly",
        "must_answer_topics": ["Leave policy"],
        "must_refuse_topics": [],
        **updates,
    }


@pytest.mark.asyncio
async def test_intake_falls_back_when_the_model_is_unavailable(tmp_path: Path):
    class BrokenLLM(FakeLLMClient):
        async def complete(self, *args, **kwargs):
            raise RuntimeError("model unavailable")

    out = await IntakeInterviewerStage().run(
        IntakeInput(brief="A policy assistant."),
        run_dir=tmp_path,
        client=BrokenLLM(),
        settings=Settings(max_retries=0),
    )
    assert isinstance(out.requirements, Requirements)
    assert (tmp_path / "requirements.json").exists()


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
    dialogue = json.loads((tmp_path / "intake_dialogue.json").read_text(encoding="utf-8"))
    assert dialogue["source"] == "auto_default"
    assert dialogue["answers"]["q1"] == "Technical engineers"
    assert dialogue["max_questions"] == 5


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
    docs = [
        LoadedDocument(
            filename="policy.txt",
            content="# HR Policy\nStaff policy content.",
            doc_type="txt",
            size_bytes=40,
        )
    ]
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
            documents=docs,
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
async def test_question_generation_truncates_more_than_five(tmp_path: Path):
    fake = FakeLLMClient()
    fake.enqueue_json(_questions(count=8))

    questions = await generate_questions(
        "A policy assistant with a clear audience.",
        "File: policy.txt\n# Staff Policy\nPolicy text.",
        client=fake,
        settings=Settings(),
        run_dir=tmp_path,
    )

    assert len(questions) == 5


@pytest.mark.asyncio
async def test_zero_questions_writes_requirements_without_prompting(tmp_path: Path):
    fake = FakeLLMClient()
    fake.enqueue_json({"questions": []})
    fake.enqueue_json(_requirements())

    def should_not_prompt(questions):
        assert questions == []
        pytest.fail("No questions should be prompted.")

    out = await IntakeInterviewerStage().run(
        IntakeInput(
            brief="A clearly scoped assistant for staff policies.",
            documents=[
                LoadedDocument(
                    filename="policy.txt",
                    content="# Staff Policy\nPolicy text.",
                    doc_type="txt",
                    size_bytes=20,
                )
            ],
            auto_mode=False,
            answer_callback=should_not_prompt,
        ),
        run_dir=tmp_path,
        client=fake,
        settings=Settings(),
    )

    assert out.questions == []
    assert (tmp_path / "requirements.json").is_file()
    assert json.loads((tmp_path / "intake_dialogue.json").read_text())["answers"] == {}


@pytest.mark.asyncio
async def test_bad_question_json_returns_no_questions():
    fake = FakeLLMClient()
    fake.enqueue("not JSON")
    fake.enqueue("still not JSON")

    questions = await generate_questions(
        "Build a staff assistant.",
        "File: policy.md\n# Scope\nPolicy text.",
        client=fake,
        settings=Settings(),
    )

    assert questions == []
    assert len(fake.calls) == 2


@pytest.mark.asyncio
async def test_question_generation_error_returns_no_questions():
    class BrokenLLM(FakeLLMClient):
        async def complete(self, *args, **kwargs):
            raise RuntimeError("model unavailable")

    questions = await generate_questions(
        "A policy assistant.",
        "File: policy.md\n# Staff Policies\nLeave and conduct rules.",
        client=BrokenLLM(),
        settings=Settings(),
    )

    assert questions == []


@pytest.mark.asyncio
async def test_questions_without_why_or_default_are_not_asked():
    fake = FakeLLMClient()
    fake.enqueue_json(
        {
            "questions": [
                {
                    "id": "q1",
                    "question": "Is there any specific topic you would like to cover?",
                }
            ]
        }
    )

    questions = await generate_questions(
        "A clearly scoped assistant for staff policies.",
        "File: policy.md\n# Staff Policies\nLeave and conduct rules.",
        client=fake,
        settings=Settings(),
    )

    assert questions == []


@pytest.mark.asyncio
async def test_interactive_answers_are_stored_as_user(tmp_path: Path, monkeypatch):
    from forgeai.orchestrator.orchestrator import _prompt_intake_questions

    fake = FakeLLMClient()
    fake.enqueue_json(_questions())
    fake.enqueue_json(_requirements())
    monkeypatch.setattr("builtins.input", lambda _prompt: "Use the supplied policy.")
    docs = [
        LoadedDocument(
            filename="policy.md",
            content="# Staff policy\nEmployees.",
            doc_type="md",
            size_bytes=25,
        )
    ]

    await IntakeInterviewerStage().run(
        IntakeInput(
            brief="An assistant for staff policy questions.",
            documents=docs,
            auto_mode=False,
            answer_callback=_prompt_intake_questions,
        ),
        run_dir=tmp_path,
        client=fake,
        settings=Settings(),
    )

    dialogue = json.loads((tmp_path / "intake_dialogue.json").read_text(encoding="utf-8"))
    assert dialogue["source"] == "user"
    assert dialogue["answers"] == {"q1": "Use the supplied policy."}


@pytest.mark.asyncio
async def test_invalid_requirements_json_retries_once_then_falls_back(tmp_path: Path):
    fake = FakeLLMClient()
    fake.enqueue("not JSON")
    fake.enqueue("still not JSON")
    requirements = await apply_answers(
        "Build an assistant for leave policies.",
        "File: leave.md\n# Annual leave\n24 days.",
        [],
        {},
        "auto_default",
        client=fake,
        settings=Settings(),
        run_dir=tmp_path,
    )

    assert len(fake.calls) == 2
    assert requirements.scope == "Build an assistant for leave policies."
    assert requirements.must_answer_topics == ["Annual leave"]
    assert (tmp_path / "intake_dialogue.json").is_file()


@pytest.mark.asyncio
async def test_uncovered_topic_answer_is_added_to_must_refuse():
    fake = FakeLLMClient()
    fake.enqueue_json(_requirements(must_answer_topics=["Visa advice"]))
    question = IntakeQuestion(
        id="uncovered_visa_advice",
        question='Should the assistant refuse "visa advice"?',
        why="The brief asks for visa advice, but the documents do not cover it.",
        default="Refuse it.",
    )
    requirements = await apply_answers(
        "An assistant that answers visa questions.",
        "File: policy.txt\n# Leave\nLeave policy.",
        [question],
        {question.id: "Yes, refuse visa advice."},
        "user",
        client=fake,
        settings=Settings(),
    )

    assert "visa advice" in [topic.lower() for topic in requirements.must_refuse_topics]
    assert "Visa advice" not in requirements.must_answer_topics


def test_docs_summary_handles_csv_corrupt_empty_and_long_documents(tmp_path: Path):
    csv_dir = tmp_path / "csv"
    csv_dir.mkdir()
    with (csv_dir / "catalog.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["item", "cost"])
        writer.writerows([[f"part-{index}", index] for index in range(5)])
    csv_summary = build_docs_summary(csv_dir)
    assert "Header: item, cost" in csv_summary
    assert "part-2" in csv_summary
    assert "part-3" not in csv_summary
    assert len(csv_summary) <= MAX_DOCS_SUMMARY_CHARS

    mixed_dir = tmp_path / "mixed"
    mixed_dir.mkdir()
    (mixed_dir / "corrupt.pdf").write_bytes(b"not a PDF")
    (mixed_dir / "empty.txt").write_text("", encoding="utf-8")
    (mixed_dir / "large.md").write_text("# Heading\n" + "long text " * 10000, encoding="utf-8")
    mixed_summary = build_docs_summary(mixed_dir)
    assert "corrupt.pdf" in mixed_summary
    assert "unreadable" in mixed_summary
    assert "large.md" in mixed_summary
    assert len(mixed_summary) <= MAX_DOCS_SUMMARY_CHARS

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    assert "No documents found" in build_docs_summary(empty_dir)

    unreadable_dir = tmp_path / "unreadable"
    unreadable_dir.mkdir()
    (unreadable_dir / "bad.pdf").write_bytes(b"not a PDF")
    assert "No readable documents" in build_docs_summary(unreadable_dir)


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
