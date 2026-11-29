"""Intake Interviewer stage — profiles docs and extracts clarified requirements."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from forgeai.core.models import Requirements
from forgeai.core.topic_filter import filter_document_topics
from forgeai.ingest.loaders import LoadedDocument
from forgeai.ingest.profiler import profile_documents
from forgeai.llm.base import Message, StageFailure
from forgeai.llm.structured import structured_call
from forgeai.settings import Settings

log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from forgeai.llm.base import LLMClient


class IntakeQuestion(BaseModel):
    id: str
    question: str
    default_assumption: str


class IntakeLLMOutput(BaseModel):
    questions: list[IntakeQuestion] = Field(max_length=5)
    inferred_scope: str
    inferred_audience: str
    inferred_tone: str
    candidate_must_answer: list[str]
    candidate_must_refuse: list[str]


@dataclass
class IntakeInput:
    brief: str
    documents: list[LoadedDocument] = field(default_factory=list)
    auto_mode: bool = True
    user_answers: dict[str, str] = field(default_factory=dict)
    answer_callback: Callable[[list[IntakeQuestion]], dict[str, str]] | None = None


@dataclass
class IntakeOutput:
    requirements: Requirements
    questions: list[IntakeQuestion] = field(default_factory=list)
    assumptions_applied: list[str] = field(default_factory=list)


class IntakeInterviewerStage:
    name = "intake"
    version = "1.0.0"

    async def run(
        self,
        input: IntakeInput,
        *,
        run_dir: Path,
        client: LLMClient,
        settings: Settings,
    ) -> IntakeOutput:
        # Check for cached/resumed output
        req_file = run_dir / "requirements.json"
        if req_file.exists():
            try:
                cached_data = json.loads(req_file.read_text())
                reqs = Requirements.model_validate(cached_data)
                return IntakeOutput(requirements=reqs)
            except (OSError, ValueError, TypeError) as exc:
                log.warning("Cached requirements are invalid and will be regenerated: %s", exc)

        # Profile the documents
        doc_prof = profile_documents(input.documents)
        prof_summary = doc_prof.to_summary_text()

        # Prompt versioning
        prompt_template = (Path("prompts") / "intake_questions.md").read_text()
        prompt_content = prompt_template.replace("{{ brief }}", input.brief).replace(
            "{{ doc_profile }}", prof_summary
        )

        system_prompt = (Path("prompts") / "intake_system.md").read_text()
        messages = [
            Message(role="system", content=system_prompt),
            Message(role="user", content=prompt_content),
        ]

        role_config = settings.role_config("builder")
        llm_out = await structured_call(
            client=client,
            messages=messages,
            schema=IntakeLLMOutput,
            model=role_config.model,
            stage=self.name,
            run_dir=run_dir,
            max_retries=settings.max_retries,
            temperature=role_config.temperature,
            timeout=role_config.timeout,
            role="builder",
        )

        if isinstance(llm_out, StageFailure):
            raise RuntimeError(f"Intake failed: {llm_out.last_validation_error or llm_out.reason}")
        parsed = llm_out
        questions = parsed.questions[:5]
        user_answers = dict(input.user_answers)
        assumptions: list[str] = []

        if not input.auto_mode and input.answer_callback is not None:
            user_answers.update(input.answer_callback(questions))

        if not input.auto_mode and user_answers:
            known_question_ids = {question.id for question in questions}
            unknown_answer_ids = user_answers.keys() - known_question_ids
            if unknown_answer_ids:
                raise ValueError(
                    "Intake answers refer to unknown question IDs: "
                    + ", ".join(sorted(unknown_answer_ids))
                )

            interview_answers = "\n".join(
                f"- {question.question}\n  Answer: {user_answers[question.id]}"
                for question in questions
                if question.id in user_answers
            )
            refinement_messages = [
                *messages,
                Message(role="assistant", content=parsed.model_dump_json()),
                Message(
                    role="user",
                    content=(
                        "Revise the inferred requirements using these interview answers. "
                        "Keep the scope grounded in the brief and documents.\n\n"
                        f"Interview answers:\n{interview_answers}"
                    ),
                ),
            ]
            refined = await structured_call(
                client=client,
                messages=refinement_messages,
                schema=IntakeLLMOutput,
                model=role_config.model,
                stage=self.name,
                run_dir=run_dir,
                max_retries=settings.max_retries,
                temperature=role_config.temperature,
                timeout=role_config.timeout,
                role="builder",
            )
            if isinstance(refined, StageFailure):
                raise RuntimeError(
                    f"Intake answer refinement failed: "
                    f"{refined.last_validation_error or refined.reason}"
                )
            parsed = refined

        # In auto mode, record default assumptions
        for q in questions:
            if input.auto_mode:
                ans = user_answers.get(q.id) or q.default_assumption
                assumptions.append(f"Assumption for '{q.question}': {ans}")
            else:
                if q.id in user_answers:
                    assumptions.append(f"User clarification: {user_answers[q.id]}")

        # Add profile warnings as open risks
        open_risks = list(doc_prof.warnings)
        if not input.documents:
            open_risks.append("No documents were provided to the agent.")

        # Ensure must_answer has at least detected topics if model was sparse
        must_answer = filter_document_topics(parsed.candidate_must_answer)
        if not must_answer and doc_prof.detected_topics:
            must_answer = filter_document_topics(doc_prof.detected_topics[:5])

        scope = parsed.inferred_scope
        if (
            not scope
            or len(scope) < 15
            or scope.lower().strip()
            in ("assistant", "agent", "ai assistant", "bot", "helpful assistant")
        ):
            scope = input.brief if input.brief else (parsed.inferred_scope or "General Assistant")

        requirements = Requirements(
            scope=scope,
            audience=parsed.inferred_audience,
            tone=parsed.inferred_tone,
            must_answer_topics=must_answer,
            must_refuse_topics=filter_document_topics(parsed.candidate_must_refuse),
            assumptions=assumptions,
            open_risks=open_risks,
        )

        # Persist requirements.json and requirements.md
        run_dir.mkdir(parents=True, exist_ok=True)
        req_file.write_text(requirements.model_dump_json(indent=2))

        assumptions_lines = (
            [f"- {a}" for a in requirements.assumptions]
            if requirements.assumptions
            else ["- None recorded"]
        )
        risks_lines = (
            [f"- {r}" for r in requirements.open_risks]
            if requirements.open_risks
            else ["- None detected"]
        )

        md_content = [
            f"# Agent Requirements: {requirements.scope}",
            f"- **Audience**: {requirements.audience}",
            f"- **Tone**: {requirements.tone}",
            "\n## Must Answer Topics:",
            *[f"- {t}" for t in requirements.must_answer_topics],
            "\n## Must Refuse Topics:",
            *[f"- {t}" for t in requirements.must_refuse_topics],
            "\n## Assumptions:",
            *assumptions_lines,
            "\n## Open Risks:",
            *risks_lines,
        ]
        (run_dir / "requirements.md").write_text("\n".join(md_content))

        return IntakeOutput(
            requirements=requirements,
            questions=questions,
            assumptions_applied=assumptions,
        )
