#!/usr/bin/env python3
"""Demonstrate the interactive intake interviewer on the committed HR example."""

from __future__ import annotations

import asyncio
import sys
import tempfile
from pathlib import Path

import httpx

from forgeai.ingest.loaders import load_directory
from forgeai.llm.ollama import OllamaClient
from forgeai.settings import get_settings
from forgeai.stages.intake import IntakeInput, IntakeInterviewerStage, IntakeQuestion

ROOT = Path(__file__).resolve().parents[1]
SOURCE_RUN = ROOT / "runs_final" / "demo_a_hr"
OUTPUT = ROOT / "docs" / "INTAKE_DEMO.md"
MODEL = "qwen2.5:3b"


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
    available = (
        {
            model_name.removesuffix(":latest")
            for row in payload.get("models", [])
            if isinstance(row, dict)
            for model_name in (row.get("name") or row.get("model"),)
            if isinstance(model_name, str)
        }
        if isinstance(payload, dict)
        else set()
    )
    if MODEL not in available:
        raise RuntimeError(
            f"Ollama is running at {base_url}, but {MODEL} is unavailable. "
            f"Pull it with `ollama pull {MODEL}`."
        )


async def _run_demo() -> None:
    brief_path = SOURCE_RUN / "brief.txt"
    docs_dir = SOURCE_RUN / "docs"
    if not brief_path.is_file() or not docs_dir.is_dir():
        raise FileNotFoundError(f"Expected a brief and documents in {SOURCE_RUN}.")

    base_settings = get_settings()
    settings = base_settings.model_copy(
        update={"default_model": MODEL, "request_timeout": 35.0, "max_retries": 0}
    )
    _check_ollama(settings.ollama_base_url)

    answers: dict[str, str] = {}

    def ask_questions(questions: list[IntakeQuestion]) -> dict[str, str]:
        use_defaults = False
        for question in questions[:5]:
            print(f"\nQuestion: {question.question}")
            if question.why:
                print(f"Why: {question.why}")
            print(f"Default: {question.default or '(no default)'}")
            try:
                answer = (
                    input("Answer (Enter accepts default): ").strip() if not use_defaults else ""
                )
            except (EOFError, KeyboardInterrupt):
                answer = ""
                use_defaults = True
            answers[question.id] = answer or question.default
            print(f"Answer: {answers[question.id]}", flush=True)
        return answers

    client = OllamaClient(
        base_url=settings.ollama_base_url,
        max_retries=0,
        timeout=settings.request_timeout,
    )
    try:
        with tempfile.TemporaryDirectory(prefix="forgeai-intake-demo-") as temp_dir:
            run_dir = Path(temp_dir)
            output = await asyncio.wait_for(
                IntakeInterviewerStage().run(
                    IntakeInput(
                        brief=brief_path.read_text(encoding="utf-8"),
                        documents=load_directory(docs_dir),
                        auto_mode=False,
                        answer_callback=ask_questions,
                    ),
                    run_dir=run_dir,
                    client=client,
                    settings=settings,
                ),
                timeout=115.0,
            )
            requirements_markdown = (run_dir / "requirements.md").read_text(encoding="utf-8")
    finally:
        await client.aclose()

    transcript = [
        "# Interactive intake demo",
        "",
        f"- **Model**: `{MODEL}`",
        "- **Answer source**: interactive CLI input (Enter accepts each default)",
        "- **Question limit**: 5",
        "",
        "## Questions and answers",
        "",
    ]
    if not output.questions:
        transcript.extend(
            ["No clarifying questions were needed for this brief and document set.", ""]
        )
        print("No clarifying questions were needed for this brief and document set.")
    for question in output.questions:
        transcript.extend(
            [
                f"### {question.question}",
                "",
                f"**Why:** {question.why or 'Clarifies an intake requirement.'}",
                "",
                f"**Answer:** {answers.get(question.id, question.default)}",
                "",
            ]
        )
    transcript.extend(["## Final requirements", "", requirements_markdown, ""])
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text("\n".join(transcript), encoding="utf-8")
    print("\nFinal requirements.md:\n")
    print(requirements_markdown)
    print(f"\nDemo evidence saved to {OUTPUT}")


def main() -> None:
    try:
        asyncio.run(_run_demo())
    except (FileNotFoundError, OSError, RuntimeError, TimeoutError, ValueError) as exc:
        print(f"Intake demo failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
