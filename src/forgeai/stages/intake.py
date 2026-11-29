"""Intake interview: summarize source documents, clarify gaps, and write requirements."""

from __future__ import annotations

import csv
import io
import json
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import AliasChoices, BaseModel, Field, ValidationError

from forgeai.core.models import Requirements
from forgeai.core.topic_filter import filter_document_topics
from forgeai.ingest.loaders import LoadedDocument
from forgeai.llm.base import Message
from forgeai.llm.budget import BudgetExhausted
from forgeai.llm.tracing import traced_complete
from forgeai.settings import Settings

if TYPE_CHECKING:
    from forgeai.llm.base import LLMClient

log = logging.getLogger(__name__)

MAX_QUESTIONS = 5
MAX_DOCS_SUMMARY_CHARS = 3000
_SUPPORTED_SUFFIXES = {".pdf", ".md", ".txt", ".csv", ".docx"}
_UNREADABLE_PREFIXES = (
    "No documents found",
    "No readable documents",
)


class IntakeQuestion(BaseModel):
    id: str
    question: str
    why: str = ""
    default: str = Field(
        default="",
        validation_alias=AliasChoices("default", "default_assumption"),
    )


class IntakeQuestionsOutput(BaseModel):
    questions: list[IntakeQuestion] = Field(default_factory=list)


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


def _read_text(path: Path) -> str:
    raw = path.read_bytes()
    for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding).strip()
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace").strip()


def _extract_file_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in (".txt", ".md"):
        return _read_text(path)
    if suffix == ".csv":
        rows = csv.reader(io.StringIO(_read_text(path)))
        header = next(rows, None)
        if not header:
            return ""
        sample_rows = [next(rows, []) for _ in range(3)]
        return "\n".join(
            [
                f"Header: {', '.join(header)}",
                *["Row: " + " | ".join(values) for values in sample_rows if values],
            ]
        )
    if suffix == ".pdf":
        from pypdf import PdfReader

        return "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages).strip()
    if suffix == ".docx":
        import docx

        document = docx.Document(str(path))
        return "\n".join(
            paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()
        ).strip()
    return ""


def _summary_blocks(entries: list[tuple[str, str]]) -> str:
    if not entries:
        return "No documents found (empty folder)."

    readable = [(name, content) for name, content in entries if content]
    blocks: list[str] = []
    per_file_cap = max(120, min(600, MAX_DOCS_SUMMARY_CHARS // len(entries)))
    for name, content in entries:
        if not content:
            body = "unreadable (empty or could not be read)"
        else:
            lines = [line.strip() for line in content.splitlines() if line.strip()]
            headings = [
                line for line in lines if line.startswith("#") or (line.isupper() and len(line) > 3)
            ][:8]
            first_lines = lines[:8]
            selected = list(dict.fromkeys([*headings, *first_lines]))
            body = "\n".join(selected)[:per_file_cap]
        blocks.append(f"File: {name}\n{body}")

    summary = "\n\n".join(blocks)[:MAX_DOCS_SUMMARY_CHARS]
    if not readable:
        summary = "No readable documents; all found files were empty or unreadable.\n\n" + summary
    return summary[:MAX_DOCS_SUMMARY_CHARS]


def build_docs_summary(folder: Path) -> str:
    """Return a short, bounded summary without allowing any one file to break intake."""
    try:
        paths = sorted(folder.iterdir())
        entries: list[tuple[str, str]] = []
        for path in paths:
            try:
                if not path.is_file() or path.suffix.lower() not in _SUPPORTED_SUFFIXES:
                    continue
            except Exception as exc:
                log.warning("Could not inspect intake document %s: %s", path.name, exc)
                entries.append((path.name, ""))
                continue
            try:
                content = _extract_file_text(path)
            except Exception as exc:
                log.warning("Could not summarize intake document %s: %s", path.name, exc)
                content = ""
            entries.append((path.name, content))
        if not entries:
            return "No documents found (empty folder)."
        return _summary_blocks(entries)
    except Exception as exc:
        log.warning("Could not inspect intake document folder %s: %s", folder, exc)
        return "No documents found (folder is missing or unreadable)."


def _loaded_docs_summary(documents: list[LoadedDocument]) -> str:
    entries = [
        (document.filename, "" if document.warning else document.content) for document in documents
    ]
    return _summary_blocks(entries)


def _has_readable_documents(docs_summary: str) -> bool:
    return bool(docs_summary.strip()) and not docs_summary.startswith(_UNREADABLE_PREFIXES)


def _strip_code_fence(content: str) -> str:
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _decode_json(content: str) -> dict[str, object] | None:
    try:
        value = json.loads(_strip_code_fence(content))
    except (json.JSONDecodeError, TypeError):
        return None
    return value if isinstance(value, dict) else None


def _normalize_questions(
    payload: dict[str, object],
) -> tuple[list[IntakeQuestion], dict[str, object] | None]:
    raw_questions = payload.get("questions")
    if not isinstance(raw_questions, list):
        return [], None
    legacy = (
        payload
        if all(
            key in payload
            for key in (
                "inferred_scope",
                "inferred_audience",
                "inferred_tone",
                "candidate_must_answer",
                "candidate_must_refuse",
            )
        )
        else None
    )
    questions: list[IntakeQuestion] = []
    for index, raw_question in enumerate(raw_questions, 1):
        if not isinstance(raw_question, dict):
            continue
        question_data = dict(raw_question)
        if legacy is not None:
            question_data.setdefault("why", "Clarifies an intake requirement.")
            question_data.setdefault("default", question_data.get("default_assumption", ""))
        try:
            question = IntakeQuestion.model_validate(
                {
                    **question_data,
                    "id": question_data.get("id") or f"q{index}",
                }
            )
        except ValidationError:
            continue
        if question.question.strip():
            if legacy is None and (not question.why.strip() or not question.default.strip()):
                continue
            questions.append(question)
    return questions[:MAX_QUESTIONS], legacy


async def _generate_questions(
    brief: str,
    docs_summary: str,
    *,
    client: LLMClient,
    settings: Settings,
    run_dir: Path | None = None,
) -> tuple[list[IntakeQuestion], dict[str, object] | None]:
    if not _has_readable_documents(docs_summary):
        return [], None

    prompt = (
        "You are the ForgeAI intake interviewer. Return only JSON with this shape: "
        '{"questions":[{"id":"...","question":"...","why":"...","default":"..."}]}. '
        "Ask at most five concise questions, and return an empty questions list when the "
        "brief is already clear. Ask only about a genuine gap: missing audience or tone, "
        "ambiguous scope, refusal boundaries, or a specific topic requested in the brief "
        "that does not appear covered by the documents. For an uncovered topic, ask whether "
        "the agent should refuse it, quote the topic in the question/why, and use an id "
        "starting with uncovered_. Do not ask generic questions or repeat information "
        "already provided. For each question, state the concrete gap in why and provide a "
        "useful default. If no concrete gap remains, return an empty list.\n\n"
        f"Brief:\n{brief}\n\nDocument summary:\n{docs_summary}"
    )
    messages = [Message(role="user", content=prompt)]
    config = settings.role_config("builder")
    last_error = ""
    for attempt in range(2):
        try:
            response = await traced_complete(
                client,
                messages,
                model=config.model,
                temperature=config.temperature,
                timeout=config.timeout,
                stage="intake",
                role="builder",
                run_dir=run_dir,
                response_format=IntakeQuestionsOutput,
            )
        except BudgetExhausted:
            raise
        except Exception as exc:
            log.warning("Intake question generation failed; proceeding without questions: %s", exc)
            return [], None

        payload = _decode_json(response.content)
        if payload is not None and isinstance(payload.get("questions"), list):
            return _normalize_questions(payload)
        last_error = "The model did not return valid intake question JSON."
        if attempt == 0:
            messages = [
                *messages,
                Message(role="assistant", content=response.content),
                Message(role="user", content=f"{last_error} Return only the required JSON object."),
            ]
    log.warning("%s Returning no intake questions.", last_error)
    return [], None


async def generate_questions(
    brief: str,
    docs_summary: str,
    *,
    client: LLMClient,
    settings: Settings,
    run_dir: Path | None = None,
) -> list[IntakeQuestion]:
    """Generate at most five evidence-aware questions; malformed output means no questions."""
    questions, _ = await _generate_questions(
        brief,
        docs_summary,
        client=client,
        settings=settings,
        run_dir=run_dir,
    )
    return questions[:MAX_QUESTIONS]


def _uncovered_topics(
    questions: list[IntakeQuestion],
    answers: dict[str, str],
) -> list[str]:
    topics: list[str] = []
    for question in questions:
        combined = f"{question.id} {question.question} {question.why}".lower()
        if "uncovered" not in combined and not any(
            phrase in combined for phrase in ("not covered", "does not cover", "not appear")
        ):
            continue
        answer = answers.get(question.id, "").strip()
        if not answer:
            continue
        topic = ""
        quoted = re.search(r'["“]([^"”]+)["”]', f"{question.question} {question.why}")
        if quoted:
            topic = quoted.group(1).strip()
        elif question.id.lower().startswith("uncovered_"):
            topic = re.sub(r"[_-]+", " ", question.id[len("uncovered_") :]).strip()
        if topic and topic.lower() not in {value.lower() for value in topics}:
            topics.append(topic)
    return topics


def _legacy_requirements(
    payload: dict[str, object],
    brief: str,
    questions: list[IntakeQuestion],
    answers: dict[str, str],
    source: Literal["user", "auto_default"],
) -> Requirements:
    must_answer = payload.get("candidate_must_answer")
    must_refuse = payload.get("candidate_must_refuse")
    assumptions = [
        (
            f"Assumption for '{question.question}': {answers[question.id]}"
            if source == "auto_default"
            else f"User clarification: {answers[question.id]}"
        )
        for question in questions
        if question.id in answers
    ]
    return Requirements(
        scope=str(payload.get("inferred_scope") or brief or "Assistant scope not specified."),
        audience=str(payload.get("inferred_audience") or "General users"),
        tone=str(payload.get("inferred_tone") or "Clear and helpful"),
        must_answer_topics=filter_document_topics(
            [value for value in must_answer if isinstance(value, str)]
            if isinstance(must_answer, list)
            else []
        ),
        must_refuse_topics=filter_document_topics(
            [value for value in must_refuse if isinstance(value, str)]
            if isinstance(must_refuse, list)
            else []
        ),
        assumptions=assumptions,
    )


def _fallback_requirements(
    brief: str,
    docs_summary: str,
    questions: list[IntakeQuestion],
    answers: dict[str, str],
    source: Literal["user", "auto_default"],
) -> Requirements:
    audience = next(
        (
            answer
            for question in questions
            if any(word in question.question.lower() for word in ("audience", "who will", "who is"))
            and (answer := answers.get(question.id, "").strip())
        ),
        "General users",
    )
    tone = next(
        (
            answer
            for question in questions
            if any(word in question.question.lower() for word in ("tone", "style"))
            and (answer := answers.get(question.id, "").strip())
        ),
        "Clear and helpful",
    )
    headings = [
        line.lstrip("# ").strip()
        for line in docs_summary.splitlines()
        if line.startswith("#") and len(line.lstrip("# ").strip()) > 3
    ]
    topics = filter_document_topics(headings[:10])
    answer_topics = _uncovered_topics(questions, answers)
    refusals = filter_document_topics(answer_topics)
    refusal_keys = {topic.casefold() for topic in refusals}
    topics = [topic for topic in topics if topic.casefold() not in refusal_keys]
    assumptions = [
        (
            f"Assumption for '{question.question}': {answers[question.id]}"
            if source == "auto_default"
            else f"User clarification: {answers[question.id]}"
        )
        for question in questions
        if question.id in answers
    ]
    return Requirements(
        scope=brief.strip() or "Assistant scope not specified.",
        audience=audience,
        tone=tone,
        must_answer_topics=topics,
        must_refuse_topics=refusals,
        assumptions=assumptions,
        open_risks=["Requirements were constructed deterministically after invalid model output."],
    )


async def apply_answers(
    brief: str,
    docs_summary: str,
    questions: list[IntakeQuestion],
    answers: dict[str, str],
    source: Literal["user", "auto_default"],
    *,
    client: LLMClient,
    settings: Settings,
    run_dir: Path | None = None,
) -> Requirements:
    """Combine interview context into validated requirements, falling back safely."""
    prompt = (
        "Return only a JSON requirements object with scope, audience, tone, "
        "must_answer_topics, must_refuse_topics, assumptions, and open_risks. Use only "
        "evidence from the brief and document summary for supported topics. Treat answers "
        "to uncovered-topic questions as instructions to put that exact topic in "
        "must_refuse_topics, never must_answer_topics. Preserve relevant groundability "
        "notes in open_risks.\n\n"
        f"Brief:\n{brief}\n\nDocument summary:\n{docs_summary}\n\n"
        f"Questions:\n{json.dumps([q.model_dump() for q in questions], ensure_ascii=False)}\n\n"
        f"Answers:\n{json.dumps(answers, ensure_ascii=False)}\n\n"
        f"Answer source: {source}"
    )
    messages = [Message(role="user", content=prompt)]
    config = settings.role_config("builder")
    parsed_requirements: Requirements | None = None
    for attempt in range(2):
        try:
            response = await traced_complete(
                client,
                messages,
                model=config.model,
                temperature=config.temperature,
                timeout=config.timeout,
                stage="intake",
                role="builder",
                run_dir=run_dir,
                response_format=Requirements,
            )
            payload = _decode_json(response.content)
            if payload is not None and all(
                key in payload for key in ("inferred_scope", "candidate_must_answer")
            ):
                parsed_requirements = _legacy_requirements(
                    payload, brief, questions, answers, source
                )
            elif payload is not None:
                requirements_payload = payload.get("requirements")
                if isinstance(requirements_payload, dict):
                    parsed_requirements = Requirements.model_validate(requirements_payload)
                else:
                    parsed_requirements = Requirements.model_validate(payload)
            if parsed_requirements is not None:
                break
        except BudgetExhausted:
            raise
        except Exception as exc:
            log.warning("Intake requirements response %s was invalid: %s", attempt + 1, exc)
        messages = [
            *messages,
            Message(
                role="user",
                content="The previous response was invalid. Return valid JSON matching the "
                "requirements schema exactly.",
            ),
        ]

    if parsed_requirements is None:
        parsed_requirements = _fallback_requirements(
            brief, docs_summary, questions, answers, source
        )

    refusals = filter_document_topics(
        [*parsed_requirements.must_refuse_topics, *_uncovered_topics(questions, answers)]
    )
    refusal_keys = {topic.casefold() for topic in refusals}
    must_answer = [
        topic
        for topic in filter_document_topics(parsed_requirements.must_answer_topics)
        if topic.casefold() not in refusal_keys
    ]
    assumptions = list(parsed_requirements.assumptions)
    for question in questions:
        if question.id not in answers:
            continue
        line = (
            f"Assumption for '{question.question}': {answers[question.id]}"
            if source == "auto_default"
            else f"User clarification: {answers[question.id]}"
        )
        if line not in assumptions:
            assumptions.append(line)
    requirements = Requirements(
        scope=parsed_requirements.scope or brief.strip() or "Assistant scope not specified.",
        audience=parsed_requirements.audience or "General users",
        tone=parsed_requirements.tone or "Clear and helpful",
        must_answer_topics=must_answer,
        must_refuse_topics=refusals,
        assumptions=assumptions,
        open_risks=parsed_requirements.open_risks,
    )
    if run_dir is not None:
        write_intake_artifacts(run_dir, requirements, questions, answers, source)
    return requirements


def write_intake_dialogue(
    run_dir: Path,
    questions: list[IntakeQuestion],
    answers: dict[str, str],
    source: Literal["user", "auto_default"],
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "intake_dialogue.json").write_text(
        json.dumps(
            {
                "questions": [question.model_dump() for question in questions[:MAX_QUESTIONS]],
                "answers": answers,
                "source": source,
                "max_questions": MAX_QUESTIONS,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )


def write_intake_artifacts(
    run_dir: Path,
    requirements: Requirements,
    questions: list[IntakeQuestion],
    answers: dict[str, str],
    source: Literal["user", "auto_default"],
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "requirements.json").write_text(
        requirements.model_dump_json(indent=2), encoding="utf-8"
    )
    md_lines = [
        f"# Agent Requirements: {requirements.scope}",
        f"- **Audience**: {requirements.audience}",
        f"- **Tone**: {requirements.tone}",
        "",
        "## Must Answer Topics",
        *[f"- {topic}" for topic in requirements.must_answer_topics or ["None listed"]],
        "",
        "## Must Refuse Topics",
        *[f"- {topic}" for topic in requirements.must_refuse_topics or ["None listed"]],
        "",
        "## Assumptions",
        *[f"- {value}" for value in requirements.assumptions or ["None recorded"]],
        "",
        "## Open Risks",
        *[f"- {value}" for value in requirements.open_risks or ["None detected"]],
        "",
        "## Intake dialogue",
        f"- **Answer source**: {source}",
        f"- **Question limit**: {MAX_QUESTIONS}",
    ]
    for question in questions[:MAX_QUESTIONS]:
        md_lines.extend(
            [
                f"- **Q:** {question.question}",
                f"  **A:** {answers.get(question.id, question.default or 'No answer provided.')}",
            ]
        )
    (run_dir / "requirements.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    write_intake_dialogue(run_dir, questions, answers, source)


class IntakeInterviewerStage:
    name = "intake"
    version = "2.0.0"

    async def run(
        self,
        input: IntakeInput,
        *,
        run_dir: Path,
        client: LLMClient,
        settings: Settings,
    ) -> IntakeOutput:
        req_file = run_dir / "requirements.json"
        if req_file.exists():
            try:
                reqs = Requirements.model_validate_json(req_file.read_text(encoding="utf-8"))
                return IntakeOutput(requirements=reqs)
            except (OSError, ValueError, TypeError) as exc:
                log.warning("Cached requirements are invalid and will be regenerated: %s", exc)

        docs_dir = run_dir / "docs"
        docs_summary = (
            build_docs_summary(docs_dir)
            if docs_dir.is_dir()
            else _loaded_docs_summary(input.documents)
        )
        questions, legacy_payload = await _generate_questions(
            input.brief,
            docs_summary,
            client=client,
            settings=settings,
            run_dir=run_dir,
        )
        questions = questions[:MAX_QUESTIONS]

        answers = dict(input.user_answers)
        if not input.auto_mode and input.answer_callback is not None and questions:
            answers.update(input.answer_callback(questions))
        for question in questions:
            if not answers.get(question.id, "").strip():
                answers[question.id] = question.default
        answers = {question.id: answers.get(question.id, "") for question in questions}
        source: Literal["user", "auto_default"] = "auto_default" if input.auto_mode else "user"

        if legacy_payload is not None and input.auto_mode:
            requirements = _legacy_requirements(
                legacy_payload, input.brief, questions, answers, source
            )
            write_intake_artifacts(run_dir, requirements, questions, answers, source)
        else:
            requirements = await apply_answers(
                input.brief,
                docs_summary,
                questions,
                answers,
                source,
                client=client,
                settings=settings,
                run_dir=run_dir,
            )
        return IntakeOutput(
            requirements=requirements,
            questions=questions,
            assumptions_applied=requirements.assumptions,
        )
