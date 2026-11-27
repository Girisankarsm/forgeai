"""Intake Interviewer stage — profiles docs and extracts clarified requirements."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from forgeai.core.models import Requirements
from forgeai.ingest.loaders import LoadedDocument
from forgeai.ingest.profiler import profile_documents
from forgeai.llm.base import Message, StageFailure
from forgeai.llm.structured import structured_call
from forgeai.settings import Settings

if TYPE_CHECKING:
    from forgeai.llm.base import LLMClient


class IntakeQuestion(BaseModel):
    id: str
    question: str
    default_assumption: str


class IntakeLLMOutput(BaseModel):
    questions: list[IntakeQuestion] = Field(default_factory=list, max_length=5)
    inferred_scope: str = "Assistant"
    inferred_audience: str = "General"
    inferred_tone: str = "Professional and concise"
    candidate_must_answer: list[str] = Field(default_factory=list)
    candidate_must_refuse: list[str] = Field(default_factory=list)


@dataclass
class IntakeInput:
    brief: str
    documents: list[LoadedDocument] = field(default_factory=list)
    auto_mode: bool = True
    user_answers: dict[str, str] = field(default_factory=dict)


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
            except Exception:
                pass

        # Profile the documents
        doc_prof = profile_documents(input.documents)
        prof_summary = doc_prof.to_summary_text()

        # Prompt versioning
        prompt_template = (Path("prompts") / "intake_questions.md").read_text()
        prompt_content = prompt_template.replace("{{ brief }}", input.brief).replace(
            "{{ doc_profile }}", prof_summary
        )

        messages = [
            Message(
                role="system",
                content=(
                    "You are ForgeAI's Intake Interviewer. Analyze the brief and documentation "
                    "profile and produce structured requirements and clarifying questions."
                ),
            ),
            Message(role="user", content=prompt_content),
        ]

        llm_out = await structured_call(
            client=client,
            messages=messages,
            schema=IntakeLLMOutput,
            model=settings.default_model,
            stage=self.name,
            run_dir=run_dir,
            max_retries=settings.max_retries,
            fallback=IntakeLLMOutput(
                inferred_scope=input.brief[:100],
                inferred_audience="Users",
                inferred_tone="Professional",
                candidate_must_answer=doc_prof.detected_topics[:5],
                candidate_must_refuse=["topics outside provided documents"],
            ),
        )

        if isinstance(llm_out, StageFailure):
            # Graceful degradation
            parsed = IntakeLLMOutput(
                inferred_scope=input.brief[:100],
                inferred_audience="Users",
                inferred_tone="Helpful and concise",
                candidate_must_answer=doc_prof.detected_topics[:5],
                candidate_must_refuse=["unsupported topics"],
            )
        else:
            parsed = llm_out

        assumptions: list[str] = []
        questions = parsed.questions[:5]

        # In auto mode, record default assumptions
        for q in questions:
            if input.auto_mode:
                ans = input.user_answers.get(q.id) or q.default_assumption
                assumptions.append(f"Assumption for '{q.question}': {ans}")
            else:
                if q.id in input.user_answers:
                    assumptions.append(f"User clarification: {input.user_answers[q.id]}")

        # Add profile warnings as open risks
        open_risks = list(doc_prof.warnings)
        if not input.documents:
            open_risks.append("No documents were provided to the agent.")

        # Ensure must_answer has at least detected topics if model was sparse
        must_answer = parsed.candidate_must_answer
        if not must_answer and doc_prof.detected_topics:
            must_answer = doc_prof.detected_topics[:5]

        requirements = Requirements(
            scope=parsed.inferred_scope,
            audience=parsed.inferred_audience,
            tone=parsed.inferred_tone,
            must_answer_topics=must_answer,
            must_refuse_topics=parsed.candidate_must_refuse or ["out-of-scope inquiries"],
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
