#!/usr/bin/env python3
"""Run the HR intake stage by itself with scripted interview answers."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import httpx

from forgeai.ingest.loaders import load_directory
from forgeai.llm.ollama import OllamaClient
from forgeai.settings import get_settings
from forgeai.stages.intake import IntakeInput, IntakeInterviewerStage, IntakeQuestion

ROOT = Path(__file__).resolve().parents[1]
SOURCE_RUN = ROOT / "runs_final" / "demo_a_hr"
TARGET_RUN = ROOT / "runs_final" / "intake_demo_hr"
MODEL = "llama3.1:8b"


def _check_ollama(base_url: str) -> None:
    try:
        response = httpx.get(f"{base_url.rstrip('/')}/api/tags", timeout=5.0)
        response.raise_for_status()
        payload = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise RuntimeError(
            f"Ollama is not running or reachable at {base_url}: {exc}. "
            "Start Ollama and rerun this script."
        ) from exc

    model_rows = payload.get("models") if isinstance(payload, dict) else None
    if not isinstance(model_rows, list):
        raise RuntimeError("Ollama returned an invalid model list from /api/tags.")
    available = {
        model_name.removesuffix(":latest")
        for row in model_rows
        if isinstance(row, dict)
        for model_name in (row.get("name") or row.get("model"),)
        if isinstance(model_name, str)
    }
    if MODEL not in available:
        raise RuntimeError(
            f"Ollama is running at {base_url}, but {MODEL} is not available. "
            f"Pull it with `ollama pull {MODEL}` and rerun this script."
        )


def _scripted_answer(question: IntakeQuestion) -> str:
    question_text = question.question.lower()
    if "audience" in question_text or "who will" in question_text or "who is" in question_text:
        return (
            "The intended audience is Northwind Maritime shore staff. "
            "Use a clear and friendly tone."
        )
    if "tone" in question_text or "style" in question_text or "how should" in question_text:
        return "Use a clear and friendly tone for Northwind Maritime shore staff."
    if "scope" in question_text or "which topics" in question_text:
        return (
            "Cover the HR policies in the supplied documents, including leave, travel and "
            "expenses, and conduct, for Northwind Maritime shore staff in a clear and "
            "friendly tone."
        )
    return (
        "Answer from the supplied HR policies. If they do not cover the question, say so "
        "clearly and direct the employee to HR. Keep the answer clear and friendly for "
        "shore staff."
    )


async def _run_intake() -> None:
    brief_path = SOURCE_RUN / "brief.txt"
    docs_dir = SOURCE_RUN / "docs"
    if not brief_path.is_file() or not docs_dir.is_dir():
        raise FileNotFoundError(f"Expected HR brief and documents under {SOURCE_RUN}.")
    if TARGET_RUN.exists():
        raise FileExistsError(
            f"Output folder already exists: {TARGET_RUN}. Preserve it or choose a fresh "
            "output folder before running the demo."
        )

    base_settings = get_settings()
    settings = base_settings.model_copy(update={"default_model": MODEL, "llm_provider": "ollama"})
    _check_ollama(settings.ollama_base_url)

    TARGET_RUN.mkdir(parents=True)
    transcript_answers: dict[str, str] = {}

    def answer_questions(questions: list[IntakeQuestion]) -> dict[str, str]:
        for question in questions[:5]:
            answer = _scripted_answer(question)
            transcript_answers[question.id] = answer
            print(f"\nQuestion: {question.question}\nAnswer: {answer}", flush=True)
        return transcript_answers

    client = OllamaClient(
        base_url=settings.ollama_base_url,
        timeout=settings.request_timeout,
    )
    try:
        output = await IntakeInterviewerStage().run(
            IntakeInput(
                brief=brief_path.read_text(encoding="utf-8"),
                documents=load_directory(docs_dir),
                auto_mode=False,
                answer_callback=answer_questions,
            ),
            run_dir=TARGET_RUN,
            client=client,
            settings=settings,
        )
    finally:
        await client.aclose()

    model_name = settings.role_config("builder").model
    transcript = [
        "# Intake interview transcript",
        f"- **Model**: `{model_name}`",
        "- **Answer source**: scripted answers (not live user input)",
        "- **Audience context**: Northwind Maritime shore staff",
        "- **Tone context**: clear and friendly",
        "",
    ]
    for question in output.questions:
        answer = transcript_answers.get(question.id)
        if answer is None:
            raise RuntimeError(f"No scripted answer was recorded for question {question.id}.")
        transcript.extend([f"## {question.question}", "", f"**Answer:** {answer}", ""])
    (TARGET_RUN / "interview_transcript.md").write_text(
        "\n".join(transcript),
        encoding="utf-8",
    )

    requirements_path = TARGET_RUN / "requirements.json"
    requirements_markdown = TARGET_RUN / "requirements.md"
    if not requirements_path.is_file() or not requirements_markdown.is_file():
        raise RuntimeError("Intake completed without writing its requirements artifacts.")
    json.loads(requirements_path.read_text(encoding="utf-8"))
    print(f"\nIntake-only interview complete: {TARGET_RUN}")
    print(f"Requirements: {requirements_path}")
    print(f"Transcript: {TARGET_RUN / 'interview_transcript.md'}")


def main() -> None:
    try:
        asyncio.run(_run_intake())
    except (FileExistsError, FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
        print(f"Intake demo failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
