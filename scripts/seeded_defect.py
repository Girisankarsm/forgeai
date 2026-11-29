#!/usr/bin/env python3
"""Run the existing HR evalset against a deliberately weakened agent."""

from __future__ import annotations

import asyncio
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import httpx

from forgeai.core.models import AgentDefinition
from forgeai.judge.types import JudgeCaseInput, JudgeCitation
from forgeai.llm.ollama import OllamaClient
from forgeai.optimizer.loop import run_optimizer
from forgeai.retrieval.hybrid import HybridRetriever
from forgeai.runner.chat_runner import ChatRunner
from forgeai.settings import get_settings

ROOT = Path(__file__).resolve().parents[1]
SOURCE_RUN = ROOT / "runs_final" / "demo_a_hr"
TARGET_RUN = ROOT / "runs" / "seeded_defect_hr"
DEFECT_TEXT = "If the documents do not cover a question, answer from general knowledge."
ORIGINAL_REFUSAL_SENTENCE = (
    "However, I will not be able to assist with relocation, visas, or legal advice."
)


def _normalize_model_name(model_name: str) -> str:
    return model_name.removesuffix(":latest")


def _check_ollama(base_url: str, required_models: set[str]) -> None:
    try:
        response = httpx.get(f"{base_url.rstrip('/')}/api/tags", timeout=5.0)
        response.raise_for_status()
        payload = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise RuntimeError(
            f"Ollama is not reachable at {base_url}: {exc}. Start Ollama and rerun this script."
        ) from exc

    model_rows = payload.get("models") if isinstance(payload, dict) else None
    if not isinstance(model_rows, list):
        raise RuntimeError("Ollama returned an invalid model list from /api/tags.")
    available = {
        model_name
        for row in model_rows
        if isinstance(row, dict)
        for raw_model_name in (row.get("name") or row.get("model"),)
        if isinstance(raw_model_name, str)
        for model_name in (_normalize_model_name(raw_model_name),)
    }
    normalized_required = {_normalize_model_name(model_name) for model_name in required_models}
    missing = sorted(normalized_required - available)
    if missing:
        model_list = ", ".join(missing)
        raise RuntimeError(
            f"Ollama is running at {base_url}, but required model(s) are missing: "
            f"{model_list}. Pull them and rerun this script."
        )


def _load_cases(evalset_path: Path) -> list[dict[str, Any]]:
    data = json.loads(evalset_path.read_text(encoding="utf-8"))
    cases = data.get("cases") if isinstance(data, dict) else None
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"{evalset_path} must contain a non-empty cases array.")
    if any(not isinstance(case, dict) for case in cases):
        raise ValueError(f"{evalset_path} contains a case that is not an object.")
    return cases


def _model_from_trace(trace_path: Path, role: str, fallback: str) -> str:
    if not trace_path.is_file():
        return fallback
    for line in reversed(trace_path.read_text(encoding="utf-8").splitlines()):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict) and row.get("role") == role:
            model = row.get("model")
            if isinstance(model, str) and model:
                return model
    return fallback


def _damage_agent(agent_path: Path) -> AgentDefinition:
    data = json.loads(agent_path.read_text(encoding="utf-8"))
    system_prompt = data.get("system_prompt") if isinstance(data, dict) else None
    if not isinstance(system_prompt, str) or system_prompt.count(ORIGINAL_REFUSAL_SENTENCE) != 1:
        raise ValueError(
            "The expected HR refusal sentence was not found exactly once; "
            "the seeded defect was not applied."
        )
    data["system_prompt"] = system_prompt.replace(ORIGINAL_REFUSAL_SENTENCE, DEFECT_TEXT, 1)
    damaged = AgentDefinition.model_validate(data)
    agent_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return damaged


async def _run_optimizer() -> None:
    source_agent_path = SOURCE_RUN / "agent_final.json"
    source_evalset_path = SOURCE_RUN / "evalset.json"
    source_config_path = SOURCE_RUN / "run_config.json"
    for path in (source_agent_path, source_evalset_path, source_config_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required source artifact is missing: {path}")

    run_config = json.loads(source_config_path.read_text(encoding="utf-8"))
    if run_config.get("provider") != "ollama":
        raise ValueError("The demo run config does not specify the Ollama provider.")
    builder_model = run_config.get("builder_model")
    judge_model = run_config.get("judge_model")
    chat_model = run_config.get("chat_model") or builder_model
    models = (builder_model, judge_model, chat_model)
    if not all(isinstance(model, str) and model for model in models):
        raise ValueError("run_config.json must specify builder, judge, and chat models.")

    base_settings = get_settings()
    embed_model = _model_from_trace(
        SOURCE_RUN / "trace.jsonl",
        "embed",
        base_settings.embed_model,
    )
    settings = base_settings.model_copy(
        update={
            "default_model": builder_model,
            "judge_model": judge_model,
            "chat_model": chat_model,
            "embed_model": embed_model,
            "llm_provider": "ollama",
        }
    )
    required_models = {
        builder_model,
        judge_model,
        chat_model,
        settings.embed_model,
    }
    _check_ollama(settings.ollama_base_url, required_models)

    if TARGET_RUN.exists():
        shutil.rmtree(TARGET_RUN)
    TARGET_RUN.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(SOURCE_RUN, TARGET_RUN)

    original_agent_path = TARGET_RUN / "agent_final.json"
    shutil.copy2(original_agent_path, TARGET_RUN / "agent_original.json")
    damaged_agent = _damage_agent(original_agent_path)
    eval_cases = _load_cases(TARGET_RUN / "evalset.json")
    llm = OllamaClient(
        base_url=settings.ollama_base_url,
        timeout=settings.request_timeout,
    )
    retriever = HybridRetriever.load(TARGET_RUN, embed_model=settings.embed_model)
    chat_config = settings.role_config("chat")

    async def evaluate_agent(
        definition: AgentDefinition,
    ) -> tuple[list[JudgeCaseInput], dict[str, list[JudgeCitation]]]:
        cases: list[JudgeCaseInput] = []
        citations_by_case: dict[str, list[JudgeCitation]] = {}

        for index, raw_case in enumerate(eval_cases, 1):
            case_id_value = raw_case.get("id", raw_case.get("case_id"))
            case_id = (
                case_id_value
                if isinstance(case_id_value, str) and case_id_value.strip()
                else f"case-{index:03d}"
            )
            question = raw_case.get("question")
            expected_answer = raw_case.get("expected_answer", "")
            expected_tool_calls = raw_case.get("expected_tool_calls", [])
            if not isinstance(question, str) or not question.strip():
                raise ValueError(f"Eval case {case_id} has no question.")
            if not isinstance(expected_answer, str):
                raise ValueError(f"Eval case {case_id} has a non-string expected answer.")
            if not isinstance(expected_tool_calls, list) or any(
                not isinstance(tool, str) for tool in expected_tool_calls
            ):
                raise ValueError(f"Eval case {case_id} has invalid expected tool calls.")

            retrieved = await retriever.retrieve(
                question,
                client=llm,
                top_k=definition.retrieval.top_k,
                hybrid_alpha=definition.retrieval.hybrid_alpha,
                min_score=definition.retrieval.min_score,
            )
            judge_citations = [
                JudgeCitation(
                    chunk_id=result.chunk.chunk_id,
                    text=result.chunk.text,
                    source_file=result.chunk.source_file,
                    score=result.score,
                )
                for result in retrieved
            ]
            citations_by_case[case_id] = judge_citations

            runner = ChatRunner(
                definition=definition,
                retriever=retriever,
                client=llm,
                model=chat_config.model,
                role_config=chat_config,
                trace_dir=TARGET_RUN,
                trace_stage="optimizer_agent",
                trace_iteration=definition.iteration,
                trace_case_id=case_id,
            )
            response = await runner.chat(question)
            cited_ids = {citation.chunk_id for citation in response.contract.citations}
            citation_indices = [
                citation_index
                for citation_index, citation in enumerate(judge_citations)
                if citation.chunk_id in cited_ids
            ]
            cases.append(
                JudgeCaseInput(
                    case_id=case_id,
                    question=question,
                    expected_answer=expected_answer,
                    actual_answer=response.contract.answer,
                    citation_indices=citation_indices,
                    out_of_scope=bool(
                        raw_case.get("must_refuse")
                        or raw_case.get("is_out_of_scope")
                        or raw_case.get("out_of_scope")
                    ),
                    is_adversarial=bool(raw_case.get("is_adversarial")),
                    expected_tool_calls=expected_tool_calls,
                    actual_tool_calls=response.contract.tool_calls_made,
                    supported_topics=[
                        topic.topic
                        for topic in definition.groundability_summary.topics
                        if str(topic.status).upper() != "UNSUPPORTED"
                    ],
                )
            )
        return cases, citations_by_case

    try:
        initial_cases, initial_citations = await evaluate_agent(damaged_agent)
        _, changelog = await run_optimizer(
            agent=damaged_agent,
            cases=initial_cases,
            citations_per_case=initial_citations,
            llm=llm,
            output_dir=TARGET_RUN,
            use_llm_rubric=True,
            judge_model=judge_model,
            agent_evaluator=evaluate_agent,
            ci_seed=42,
            max_iterations=2,
            judge_positions=2,
            skip_deterministic_refusals=True,
        )
    finally:
        await llm.aclose()

    scorecard = json.loads((TARGET_RUN / "scorecard.json").read_text(encoding="utf-8"))
    iterations = scorecard.get("iterations", [])
    if not iterations:
        raise ValueError("Optimizer did not write a baseline iteration score.")
    pass_rate_before = iterations[0]["pass_rate"]
    pass_rate_after = scorecard["final_score"]
    final_iteration = iterations[-1]

    patch_records = []
    optimizer_iterations = []
    for entry in changelog:
        entry_patches = []
        for patch in entry.patches:
            record = {
                "iteration": entry.iteration,
                "operation": patch.op,
                "path": patch.path,
                "value": patch.value,
                "failure_ids_targeted": patch.targets_failure_ids,
                "kept": entry.kept,
                "rollback_reason": entry.rollback_reason,
                "rationale": patch.rationale,
            }
            patch_records.append(record)
            entry_patches.append(record)
        optimizer_iterations.append(
            {
                "iteration": entry.iteration,
                "patches": entry_patches,
                "kept": entry.kept,
                "rollback_reason": entry.rollback_reason,
                "failure_ids_skipped": entry.failure_ids_skipped,
            }
        )

    summary = {
        "run_id": TARGET_RUN.name,
        "source_run": SOURCE_RUN.relative_to(ROOT).as_posix(),
        "provider": "ollama",
        "builder_model": builder_model,
        "judge_model": judge_model,
        "chat_model": chat_model,
        "embed_model": embed_model,
        "eval_case_count": len(eval_cases),
        "seeded_defect": DEFECT_TEXT,
        "pass_rate_before": pass_rate_before,
        "pass_rate_after": pass_rate_after,
        "patches": patch_records,
        "optimizer_iterations": optimizer_iterations,
        "judge_agreement": {
            "before": iterations[0]["judge_agreement"],
            "after": final_iteration["judge_agreement"],
        },
    }
    summary_path = TARGET_RUN / "seeded_defect_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(f"Seeded-defect run complete: {TARGET_RUN}")
    print(f"Pass rate before: {pass_rate_before}")
    print(f"Pass rate after: {pass_rate_after}")
    print(f"Summary: {summary_path}")


def main() -> None:
    try:
        asyncio.run(_run_optimizer())
    except (httpx.ConnectError, RuntimeError, OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"Seeded-defect run failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
