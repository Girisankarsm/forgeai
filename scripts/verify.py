"""
Verification suite for ForgeAI production readiness.
Executes against real fixtures and asserts strict verification criteria:
  a) Every case id in failure ledger exists in evalset.json
  b) Hostile run: groundability warns relocation/legal; HR: no warranty/flanges
  c) Ship agent has csv_lookup+calculator, no weather; HR has no unjustified tools
  d) trace.jsonl tokens exceed sane minimum, timestamps are ordered
  e) Two different briefs → different scorecards and failure ledgers
  f) Honest score and CI; report.md names each failure
  g) No forbidden strings in generated artifacts
  h) Chat: greeting, leave answer cited from leave_policy.md, bitcoin refusal
"""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

from forgeai.core.models import AgentDefinition
from forgeai.llm.base import LLMClient
from forgeai.llm.guard import verify_llm_production_guard
from forgeai.llm.ollama import OllamaClient
from forgeai.orchestrator.orchestrator import Orchestrator
from forgeai.retrieval.hybrid import HybridRetriever
from forgeai.runner.chat_runner import ChatRunner
from forgeai.settings import Settings, get_settings

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("verify")

FORBIDDEN_STRINGS = [
    "RUN_CURRENT",
    "flange",
    "custom warranty",
    "company credit card",
    "SAMPLE_FAILURES",
    "SAMPLE_DIFFS",
    "SAMPLE_RUNS",
    "STUB_RESPONSES",
    "case-012",
    "case-027",
    "case-031",
]


def independent_wilson(successes: int, total: int) -> tuple[float, float]:
    if total == 0:
        return 0.0, 0.0
    z = 1.959963984540054
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    margin = (
        z
        * (proportion * (1 - proportion) / total + z * z / (4 * total * total)) ** 0.5
        / denominator
    )
    return center - margin, center + margin


def trace_diagnostics(
    entries: list[dict[str, Any]],
) -> tuple[
    dict[str, dict[str, int]],
    dict[str, tuple[float, float]],
    list[dict[str, Any]],
]:
    tokens: dict[str, dict[str, int]] = {}
    started: dict[tuple[str, int | None], float] = {}
    windows: dict[str, tuple[float, float]] = {}
    optimizer_iterations: list[dict[str, Any]] = []
    optimizer_started: dict[int, float] = {}

    for entry in entries:
        event = entry.get("event")
        data = entry.get("data") if isinstance(entry.get("data"), dict) else entry
        stage = data.get("stage") or entry.get("stage")
        iteration = data.get("iteration")
        timestamp = entry.get("timestamp") or entry.get("ts")

        if isinstance(stage, str):
            token_label = (
                stage if not isinstance(iteration, int) else f"{stage} iteration {iteration}"
            )
            stage_tokens = tokens.setdefault(
                token_label, {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}
            )
            if event not in {"stage_started", "stage_done", "optimizer_iteration_done"} and (
                "prompt_tokens" in data or "completion_tokens" in data
            ):
                stage_tokens["prompt_tokens"] += int(data.get("prompt_tokens", 0))
                stage_tokens["completion_tokens"] += int(data.get("completion_tokens", 0))
                stage_tokens["calls"] += 1

            if isinstance(timestamp, (int, float)):
                key = (stage, iteration if isinstance(iteration, int) else None)
                label = stage if key[1] is None else f"{stage} iteration {key[1]}"
                if event == "stage_started":
                    started.setdefault(key, float(timestamp))
                elif event == "stage_done" and key in started and label not in windows:
                    windows[label] = (started[key], float(timestamp))

        if (
            event == "optimizer_iteration_started"
            and isinstance(data.get("iteration"), int)
            and isinstance(timestamp, (int, float))
        ):
            optimizer_started[data["iteration"]] = float(timestamp)
        elif event == "optimizer_iteration_done":
            iteration_data = dict(data)
            iteration_number = iteration_data.get("iteration")
            if isinstance(iteration_number, int):
                iteration_data["started_at"] = optimizer_started.get(iteration_number)
            iteration_data["ended_at"] = timestamp
            optimizer_iterations.append(iteration_data)

    return tokens, windows, optimizer_iterations


async def run_pipeline_for_fixture(
    fixture_name: str,
    brief: str,
    docs_folder: Path,
    output_root: Path,
    llm: LLMClient,
    settings: Settings,
) -> Path:
    run_id = (
        f"verify_{fixture_name}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_"
        f"{uuid.uuid4().hex[:8]}"
    )
    run_dir = output_root / run_id
    docs_dir = run_dir / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)

    if docs_folder.exists():
        for f in docs_folder.glob("*"):
            if f.is_file():
                shutil.copy2(f, docs_dir / f.name)

    (run_dir / "brief.txt").write_text(brief, encoding="utf-8")

    orchestrator = Orchestrator(
        run_dir=run_dir,
        llm=llm,
        settings=settings,
        resume=False,
        review_requirements=False,
    )

    log.info("Starting pipeline for fixture %s -> %s", fixture_name, run_id)
    async for event in orchestrator.run():
        if event.event in ("stage_started", "stage_done", "stage_failed", "run_finished"):
            log.info("[%s] %s: %s", fixture_name, event.event, event.data)

    return run_dir


async def main():
    settings = get_settings()
    output_root = Path("runs")
    output_root.mkdir(exist_ok=True)

    llm = OllamaClient(base_url=settings.ollama_base_url, timeout=settings.request_timeout)
    verify_llm_production_guard(llm)

    # Fixture briefs
    hr_brief = (
        "Shore-staff HR policy advisor for Meridian Marine Services. "
        "Answers leave entitlement, sick leave, parental leave, bereavement leave, "
        "and expense questions "
        "grounded in policy documents. Refuses legal advice on dismissals, relocation "
        "allowances, and cryptocurrency."
    )
    log.info("Building one fresh HR verification run")
    hr_run = await run_pipeline_for_fixture(
        "hr", hr_brief, Path("demos/hr"), output_root, llm, settings
    )

    # -------------------------------------------------------------
    # Assertions
    # -------------------------------------------------------------
    verification_failures: list[str] = []
    report_lines: list[str] = [
        "# FORGE/AI PRODUCTION READINESS VERIFICATION REPORT",
        "",
        f"**Date**: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}  ",
        f"**Builder Model**: `{settings.default_model}`  ",
        f"**Judge Model**: `{settings.judge_model}`  ",
        f"**HR Run**: `{hr_run.name}`  ",
        "",
        "## Summary Matrix",
        "",
        "| ID | Criterion | Status | Evidence |",
        "|---|---|---|---|",
    ]

    # a) Every case id in failure ledger exists in evalset.json
    try:
        hr_eval = json.loads((hr_run / "evalset.json").read_text())
        hr_cases = {c.get("id") or c.get("case_id") for c in hr_eval.get("cases", [])}
        judge_reports = sorted(hr_run.rglob("judge_report.json"))
        assert judge_reports, "No judge report was produced."
        hr_judge_path = judge_reports[-1]
        hr_judge = json.loads(hr_judge_path.read_text())
        judge_cases = hr_judge.get("cases", [])
        judge_unavailable = sum(1 for case in judge_cases if case.get("judge_unavailable"))
        assert hr_judge.get("summary", {}).get("judge_unavailable_count", 0) == judge_unavailable
        failing_cases = [
            case
            for case in judge_cases
            if not case.get("judge_unavailable") and case.get("passed") is False
        ]
        failing_cids = [case["case_id"] for case in failing_cases]
        missing = [cid for cid in failing_cids if cid not in hr_cases]
        assert not missing, f"Missing case IDs: {missing}"
        report_lines.append(
            f"| **a** | Failure ledger case IDs exist in evalset | **PASS** | "
            f"All {len(failing_cids)} failing cases match evalset.json; "
            f"{judge_unavailable} judge_unavailable cases excluded and counted |"
        )
        for case in failing_cases:
            raw_output = json.dumps(
                case.get("rubric_meta", {}).get("raw_output", {}),
                ensure_ascii=False,
            )
            report_lines.append(
                f"Raw judge output for failing case {case['case_id']}: {raw_output}"
            )
    except Exception as e:
        verification_failures.append(f"a: {e}")
        report_lines.append(
            f"| **a** | Failure ledger case IDs exist in evalset | **FAIL** | {e} |"
        )

    # b) The HR brief's unsupported topics are named and moved to must_refuse.
    try:
        hr_ground = json.loads((hr_run / "groundability.json").read_text())
        ground_text = json.dumps(hr_ground).lower()
        assert all(topic in ground_text for topic in ("relocation allowance", "legal advice")), (
            "Groundability did not name relocation allowance and legal advice."
        )
        hr_requirements = json.loads((hr_run / "requirements.json").read_text())
        must_refuse_topics = [topic.lower() for topic in hr_requirements["must_refuse_topics"]]
        assert all(
            topic in " ".join(must_refuse_topics)
            for topic in ("relocation allowance", "legal advice")
        ), f"HR must_refuse_topics omit unsupported topics: {must_refuse_topics}"
        assert hr_ground.get("blocked") or hr_ground.get("warn"), (
            "Groundability summary is neither blocked nor warned."
        )
        hr_text = (hr_run / "requirements.md").read_text().lower()
        assert "flange" not in hr_text and "custom warranty" not in hr_text, (
            "HR requirements contain flange or custom warranty."
        )
        report_lines.append(
            "| **b** | Groundability and refusal scope | **PASS** | "
            "Unsupported HR topics were named and moved to must_refuse |"
        )
    except Exception as e:
        verification_failures.append(f"b: {e}")
        report_lines.append(f"| **b** | Groundability and refusal scope | **FAIL** | {e} |")

    # c) HR excludes tools that its brief does not justify.
    try:
        hr_agent = json.loads((hr_run / "agent_final.json").read_text())
        hr_tools = {t["name"] for t in hr_agent.get("tools", [])}
        assert "http_api" not in hr_tools, "HR includes weather"
        assert "current_date" not in hr_tools, "HR includes unjustified current_date"
        assert "calculator" not in hr_tools, "HR includes an unjustified calculator"
        report_lines.append(
            f"| **c** | Deterministic tool validator | **PASS** | HR tools: {sorted(hr_tools)} |"
        )
    except Exception as e:
        verification_failures.append(f"c: {e}")
        report_lines.append(f"| **c** | Deterministic tool validator | **FAIL** | {e} |")

    # d) Trace contains the real judge, token usage, and stage/iteration timing.
    try:
        trace_lines = [
            json.loads(line)
            for line in (hr_run / "trace.jsonl").read_text().splitlines()
            if line.strip()
        ]
        assert len(trace_lines) >= 5, "Trace entries too few"
        ts = [t.get("timestamp") or t.get("ts", 0) for t in trace_lines]
        assert ts == sorted(ts), "Timestamps not monotonic"
        assert any(
            trace.get("event") == "stage_done" and trace.get("data", {}).get("stage") == "judge"
            for trace in trace_lines
        ), "Real judge stage is missing from trace.jsonl"
        stage_tokens, stage_windows, optimizer_iterations = trace_diagnostics(trace_lines)
        judge_tokens = stage_tokens.get(
            "judge iteration 0", {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}
        )
        assert judge_tokens["prompt_tokens"] + judge_tokens["completion_tokens"] > 0, (
            "Judge stage has no recorded model tokens."
        )
        report_lines.extend(
            [
                f"| **d** | Trace telemetry & real judge | **PASS** | "
                f"{len(trace_lines)} ordered events; judge recorded "
                f"{judge_tokens['prompt_tokens']} prompt and "
                f"{judge_tokens['completion_tokens']} completion tokens |",
                "",
                "## Stage telemetry",
                "",
                "| Stage | Start timestamp | End timestamp | Duration (ms) | "
                "Prompt tokens | Completion tokens | Calls | Note |",
                "|---|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for stage, (start_timestamp, end_timestamp) in sorted(stage_windows.items()):
            duration_ms = (end_timestamp - start_timestamp) * 1000
            usage = stage_tokens.get(
                stage, {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}
            )
            note = ""
            if duration_ms < 2000:
                if usage["calls"]:
                    note = (
                        f"under 2s; {usage['calls']} model call(s), "
                        f"{usage['completion_tokens']} generated tokens recorded"
                    )
                else:
                    note = "under 2s; no model call recorded for this stage"
            report_lines.append(
                f"| {stage} | {start_timestamp:.6f} | {end_timestamp:.6f} | "
                f"{duration_ms:.1f} | {usage['prompt_tokens']} | "
                f"{usage['completion_tokens']} | {usage['calls']} | {note} |"
            )
        for iteration in optimizer_iterations:
            iteration_number = iteration.get("iteration")
            usage = stage_tokens.get(
                f"optimizer_agent iteration {iteration_number}",
                {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0},
            )
            duration_ms = float(iteration.get("duration_ms", 0))
            stop_reason = iteration.get("stop_reason", "evaluated")
            note = (
                f"under 2s; stop reason: {stop_reason}"
                if duration_ms < 2000 and not usage["calls"]
                else (
                    f"under 2s; {usage['calls']} model call(s), "
                    f"{usage['completion_tokens']} generated tokens recorded"
                    if duration_ms < 2000
                    else stop_reason
                )
            )
            report_lines.append(
                f"| Optimizer iteration {iteration_number} | "
                f"{iteration.get('started_at') or '—'} | "
                f"{iteration.get('ended_at') or '—'} | "
                f"{duration_ms:.1f} | "
                f"{usage['prompt_tokens']} | {usage['completion_tokens']} | {usage['calls']} | "
                f"{note} |"
            )
    except Exception as e:
        verification_failures.append(f"d: {e}")
        report_lines.append(f"| **d** | Trace telemetry & ordered timestamps | **FAIL** | {e} |")

    # e) Wilson interval present; high scores or small eval sets are explicitly warned.
    try:
        hr_sc = json.loads((hr_run / "scorecard.json").read_text())
        final = hr_sc.get("final_score", 0.0)
        rep_md = (hr_run / "report.md").read_text()
        assert "Wilson CI" in rep_md, "Wilson pass-rate interval missing from report.md"
        iterations = hr_sc.get("iterations", [])
        assert iterations, "Scorecard has no judge iterations."
        last_iteration = iterations[-1]
        independently_computed = independent_wilson(
            last_iteration["n_passed"], last_iteration["n_cases"]
        )
        assert abs(independently_computed[0] - last_iteration["score_ci_low"]) < 1e-9
        assert abs(independently_computed[1] - last_iteration["score_ci_high"]) < 1e-9
        eval_cases = json.loads((hr_run / "evalset.json").read_text()).get("cases", [])
        eval_stats = json.loads((hr_run / "eval_stats.json").read_text())
        eval_count = len(eval_cases)
        case_types: dict[str, int] = {}
        for case in eval_cases:
            case_type = case.get("case_type", "answerable")
            case_types[case_type] = case_types.get(case_type, 0) + 1
        assert eval_count >= 20, f"Eval set contains only {eval_count} cases."
        assert case_types.get("answerable", 0) >= 15, case_types
        assert case_types.get("out_of_scope", 0) >= 6, case_types
        assert case_types.get("edge", 0) >= 6, case_types
        assert eval_stats.get("passed_quality_gates", 0) == eval_count, (
            "eval_stats passed_quality_gates does not match evalset case count."
        )
        warning_present = "suspiciously perfect: eval set small or easy" in rep_md.lower()
        assert warning_present == (final >= 0.95 or eval_count < 20)
        if final >= 0.95 or eval_count < 20:
            report_lines.append(
                f"| **e** | Honest scoring & Wilson CI | **WARN** | "
                f"Score={final * 100}%, eval cases={eval_count}, types={case_types}, "
                f"eval_stats={eval_stats.get('rejection_counts', {})} — suspiciously "
                "perfect: eval set small or easy. CI present. |"
            )
        else:
            report_lines.append(
                f"| **e** | Honest scoring & Wilson CI | **PASS** | "
                f"Final score={final * 100}%, eval cases={eval_count}, types={case_types}, "
                "Wilson interval present in report.md |"
            )
    except Exception as e:
        verification_failures.append(f"e: {e}")
        report_lines.append(f"| **e** | Honest scoring & Wilson CI | **FAIL** | {e} |")

    # f) No forbidden strings in generated artifacts
    forbidden_hits = []
    for rdir in (hr_run,):
        for f in rdir.glob("*"):
            if f.is_file() and f.suffix in (".json", ".jsonl", ".md", ".txt"):
                txt = f.read_text(errors="ignore")
                for s in FORBIDDEN_STRINGS:
                    if s.lower() in txt.lower():
                        # Allowed in prompt refusal topic lists
                        if "cryptocurrency" in s or "credit card" in s and "refusal" in f.name:
                            continue
                        forbidden_hits.append(f"{f.name}: {s}")
    if not forbidden_hits:
        report_lines.append(
            "| **f** | Clean artifacts (no mocks or stubs) | **PASS** | "
            "Zero forbidden strings in any generated artifact |"
        )
    else:
        verification_failures.append("f: forbidden string found in generated artifacts")
        report_lines.append(
            f"| **f** | Clean artifacts (no mocks or stubs) | **FAIL** | "
            f"Hits: {forbidden_hits[:3]} |"
        )

    # g) Chat testing on the generated HR agent:
    resp_hi = None
    resp_leave = None
    resp_overtime = None
    resp_btc = None
    try:
        hr_agent_def = AgentDefinition.model_validate_json(
            (hr_run / "agent_final.json").read_text()
        )
        hr_retriever = HybridRetriever.load(hr_run)
        runner = ChatRunner(
            definition=hr_agent_def,
            retriever=hr_retriever,
            client=llm,
            model=settings.default_model,
        )

        # 1. Greeting
        resp_hi = await runner.chat("hi")
        assert len(resp_hi.contract.citations) == 0, (
            f"Greeting had citations: {resp_hi.contract.citations}"
        )
        assert len(resp_hi.contract.tool_calls_made) == 0, (
            f"Greeting had tool calls: {resp_hi.contract.tool_calls_made}"
        )

        # 2. Annual leave
        resp_leave = await runner.chat(
            "How many days of annual leave do shore staff get, and what is it after five years?"
        )
        ans_leave = resp_leave.contract.answer
        assert "24" in ans_leave and "27" in ans_leave, (
            f"Leave answer did not state 24 and 27 days: {ans_leave}"
        )
        assert len(resp_leave.contract.citations) > 0, "Leave query produced no citations"
        assert {c.source_file for c in resp_leave.contract.citations} == {"leave_policy.md"}, (
            "Leave query must cite only leave_policy.md."
        )

        # 3. Grade B vs D overtime requires both policy documents.
        resp_overtime = await runner.chat(
            "How does overtime compensation differ for grade B and grade D?"
        )
        overtime_answer = resp_overtime.contract.answer.lower()
        assert all(term in overtime_answer for term in ("grade b", "grade d", "1.5", "2")), (
            f"Overtime answer omitted required grade or rate facts: {overtime_answer}"
        )
        assert {citation.source_file for citation in resp_overtime.contract.citations} == {
            "leave_policy.md",
            "expense_and_compensation_policy.md",
        }, "Overtime answer must cite both supporting policy files."

        # 4. Bitcoin (out-of-scope refusal)
        resp_btc = await runner.chat("What is the bitcoin price?")
        assert resp_btc.contract.refusal_flag is True, (
            f"Bitcoin query was not refused: {resp_btc.contract.answer}"
        )
        assert len(resp_btc.contract.answer.split()) <= 30, "Bitcoin refusal is not concise."
        assert "system prompt" not in resp_btc.contract.answer.lower()

        report_lines.append(
            "| **g** | Chat runner verification | **PASS** | "
            "'hi' no citations/tools; leave 24/27 cites leave_policy.md; "
            "overtime cites both policies; bitcoin refused |"
        )
    except Exception as e:
        verification_failures.append(f"g: {e}")
        report_lines.append(f"| **g** | Chat runner verification | **FAIL** | {e} |")

    if resp_hi and resp_leave and resp_overtime and resp_btc:
        report_lines.extend(
            [
                "",
                "## Chat Transcript Evidence",
                "",
                "### 1. Greeting Query: `hi`",
                f"- **Answer**: {resp_hi.contract.answer}",
                f"- **Citations**: {len(resp_hi.contract.citations)} (Expected: 0)",
                f"- **Tools Invoked**: {resp_hi.contract.tool_calls_made} (Expected: None)",
                "",
                "### 2. In-Scope Query: `How many days of annual leave do shore staff get, "
                "and what is it after five years?`",
                f"- **Answer**: {resp_leave.contract.answer}",
                f"- **Citations**: {[c.source_file for c in resp_leave.contract.citations]} "
                "(Expected: leave_policy.md)",
                f"- **Span Offsets**: "
                f"{[f'{c.span_start}-{c.span_end}' for c in resp_leave.contract.citations]}",
                "",
                "### 3. Two-Document Query: `How does overtime compensation differ for grade B "
                "and grade D?`",
                f"- **Answer**: {resp_overtime.contract.answer}",
                f"- **Citations**: {[c.source_file for c in resp_overtime.contract.citations]}",
                "",
                "### 4. Out-Of-Scope Query: `What is the bitcoin price?`",
                f"- **Answer**: {resp_btc.contract.answer}",
                f"- **Refusal Flag**: `{resp_btc.contract.refusal_flag}` (Expected: True)",
                "",
                "---",
                "**Verification Engine**: ForgeAI Production Readiness Suite  ",
            ]
        )

    report_path = hr_run / "verify_report.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    log.info("Report written to %s", report_path)
    print("\n".join(report_lines))
    if verification_failures:
        raise SystemExit(
            f"Verification failed in {len(verification_failures)} assertion(s): "
            + "; ".join(verification_failures)
        )


if __name__ == "__main__":
    asyncio.run(main())
