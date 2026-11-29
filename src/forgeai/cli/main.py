"""ForgeAI CLI — entry point for all forge commands."""

import asyncio
import contextlib
import json
import logging
import math
from collections import Counter
from datetime import UTC, datetime
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Literal

import typer

from forgeai.core.profiles import EvaluationProfile, get_profile
from forgeai.judge.types import JudgeCaseOutput
from forgeai.optimizer.classifier import classify_failure
from forgeai.settings import Settings, validate_model_families

app = typer.Typer(
    name="forge",
    help="ForgeAI: agent that builds agents.",
    no_args_is_help=True,
)


def _configure_chat_logging(*, verbose: bool, log_level: str) -> None:
    import structlog

    level = (
        logging.DEBUG
        if verbose or log_level.upper() == "DEBUG"
        else logging.INFO
    )
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(level))


def _prompt_chat_user() -> str:
    typer.echo("You: ", nl=False)
    return input()


def _append_evaluation_record(
    scorecard_path: Path,
    judge_report_path: Path,
    *,
    label: str,
) -> dict[str, Any]:
    from forgeai.core.metrics import wilson_interval

    scorecard = json.loads(scorecard_path.read_text(encoding="utf-8"))
    judge_report = json.loads(judge_report_path.read_text(encoding="utf-8"))
    if not isinstance(scorecard, dict) or not isinstance(judge_report, dict):
        raise ValueError("Scorecard and judge report must contain JSON objects.")
    summary = judge_report.get("summary")
    if not isinstance(summary, dict):
        raise ValueError("Judge report is missing its summary.")
    n_cases = summary.get("n_cases")
    n_passed = summary.get("passed", summary.get("n_passed"))
    if (
        not isinstance(n_cases, int)
        or isinstance(n_cases, bool)
        or not isinstance(n_passed, int)
        or isinstance(n_passed, bool)
        or n_cases < 0
        or not 0 <= n_passed <= n_cases
    ):
        raise ValueError("Judge report has invalid pass counts.")

    ci_low, ci_high = wilson_interval(n_passed, n_cases)
    categories: Counter[str] = Counter()
    cases = judge_report.get("cases", [])
    if not isinstance(cases, list):
        raise ValueError("Judge report cases must be an array.")
    for case in cases:
        if not isinstance(case, dict) or case.get("passed") is not False:
            continue
        if case.get("judge_unavailable"):
            continue
        checks = case.get("checks", [])
        rubric_meta = case.get("rubric_meta", {})
        if not isinstance(checks, list) or not isinstance(rubric_meta, dict):
            raise ValueError("Judge report contains invalid case details.")
        output = JudgeCaseOutput(
            case_id=str(case.get("case_id", "")),
            det_score=float(case.get("det_score") or 0.0),
            rub_score=(
                float(case["rub_score"])
                if isinstance(case.get("rub_score"), (int, float))
                else None
            ),
            final_score=(
                float(case["final_score"])
                if isinstance(case.get("final_score"), (int, float))
                else None
            ),
            checks=checks,
            rubric_meta=rubric_meta,
            passed=False,
            judge_unavailable=False,
        )
        categories[classify_failure(output).value] += 1

    calibration = judge_report.get("calibration", {})
    if not isinstance(calibration, dict):
        raise ValueError("Judge report calibration must be an object.")
    record: dict[str, Any] = {
        "label": label,
        "timestamp": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "source": "evaluation/judge_report.json",
        "n_cases": n_cases,
        "n_passed": n_passed,
        "n_failing": n_cases - n_passed,
        "pass_rate": n_passed / n_cases if n_cases else 0.0,
        "pass_rate_ci_low": ci_low,
        "pass_rate_ci_high": ci_high,
        "ci_method": "wilson",
        "mean_score": summary.get("mean_score", 0.0),
        "judge_agreement": calibration.get("pearson_r"),
        "judge_unavailable_count": summary.get("judge_unavailable_count", 0),
        "per_category": dict(categories),
    }

    evaluations = scorecard.setdefault("evaluations", [])
    if not isinstance(evaluations, list):
        raise ValueError("Scorecard evaluations must be an array.")
    evaluations.append(record)
    scorecard["final_score"] = record["pass_rate"]
    scorecard["final_mean_score"] = record["mean_score"]
    scorecard_path.write_text(json.dumps(scorecard, indent=2), encoding="utf-8")
    return record


def _settings_with_models(
    settings: Settings,
    builder_model: str | None,
    judge_model: str | None,
) -> Settings:
    selected_builder = builder_model or settings.default_model
    selected_judge = judge_model or settings.judge_model
    validate_model_families(selected_builder, selected_judge)
    updates: dict[str, Any] = {
        "default_model": selected_builder,
        "judge_model": selected_judge,
    }
    if builder_model is not None:
        updates["chat_model"] = None
    return settings.model_copy(update=updates)


def _trace_call_count(trace_path: Path) -> int:
    if not trace_path.exists():
        return 0
    count = 0
    with trace_path.open(encoding="utf-8") as trace:
        for line in trace:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict) and "prompt_hash" in record:
                count += 1
    return count


def _recent_role_latencies(
    runs_dir: Path,
    models: dict[str, str],
) -> dict[str, float]:
    records: dict[str, deque[tuple[str, float]]] = defaultdict(lambda: deque(maxlen=1000))
    trace_files = sorted(
        runs_dir.glob("*/trace.jsonl"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )[:5]
    for path in trace_files:
        try:
            with path.open(encoding="utf-8") as trace:
                tail = deque(trace, maxlen=1000)
        except OSError:
            continue
        for line in tail:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            role = record.get("role")
            model = record.get("model")
            latency = record.get("latency_ms")
            if (
                isinstance(role, str)
                and isinstance(model, str)
                and isinstance(latency, (int, float))
                and latency > 0
            ):
                records[role].append((model, float(latency)))

    estimates: dict[str, float] = {}
    defaults = {"builder": 30_000.0, "chat": 30_000.0, "judge": 60_000.0, "embed": 100.0}
    for role, model in models.items():
        matching = [latency for seen_model, latency in records[role] if seen_model == model]
        available = matching or [latency for _, latency in records[role]]
        estimates[role] = (
            sum(available) / len(available) if available else defaults.get(role, 30_000.0)
        )
    return estimates


def _estimated_work(profile: EvaluationProfile, settings: Settings) -> tuple[int, float]:
    role_models = {
        "builder": settings.role_config("builder").model,
        "chat": settings.role_config("chat").model,
        "judge": settings.role_config("judge").model,
        "embed": settings.role_config("embed").model,
    }
    latencies = _recent_role_latencies(settings.runs_dir, role_models)
    builder_calls = 20 + 54
    chat_calls = profile.score_case_count * (1 + profile.optimizer_rounds)
    judge_calls = (
        profile.score_case_count * (1 + profile.optimizer_rounds) * profile.judge_positions
    )
    embed_calls = profile.score_case_count * 2 + 30
    calls = builder_calls + chat_calls + judge_calls + embed_calls
    seconds = (
        builder_calls * latencies["builder"]
        + chat_calls * latencies["chat"]
        + judge_calls * latencies["judge"]
        + embed_calls * latencies["embed"]
    ) / 1000
    return calls, seconds


def _estimated_eval_work(
    case_count: int,
    profile: EvaluationProfile,
    settings: Settings,
) -> tuple[int, float]:
    models = {
        "chat": settings.role_config("chat").model,
        "judge": settings.role_config("judge").model,
        "embed": settings.role_config("embed").model,
    }
    latencies = _recent_role_latencies(settings.runs_dir, models)
    calls = case_count * (2 + profile.judge_positions)
    seconds = (
        case_count * latencies["chat"]
        + case_count * profile.judge_positions * latencies["judge"]
        + case_count * latencies["embed"]
    ) / 1000
    return calls, seconds


async def _monitor_progress(
    trace_path: Path,
    *,
    starting_calls: int,
    estimated_calls: int,
    started_at: float,
) -> None:
    last_count = -1
    while True:
        current = await asyncio.to_thread(_trace_call_count, trace_path)
        done = max(0, current - starting_calls)
        if done != last_count:
            elapsed = time.monotonic() - started_at
            rate = elapsed / done if done else 0.0
            remaining = max(0, estimated_calls - done) * rate
            typer.echo(
                f"[progress] calls {done}/{estimated_calls} estimated; "
                f"about {math.ceil(remaining / 60)} min remaining"
            )
            last_count = done
        await asyncio.sleep(2)


@app.command()
def doctor() -> None:
    """Check the local model server, required models, run storage, and API port."""
    import socket
    import tempfile

    import httpx

    from forgeai.settings import get_settings

    settings = get_settings()
    failed = False

    def report(ok: bool, label: str, detail: str) -> None:
        nonlocal failed
        prefix = "PASS" if ok else "FAIL"
        color = typer.colors.GREEN if ok else typer.colors.RED
        typer.secho(f"{prefix} {label}: {detail}", fg=color)
        failed = failed or not ok

    pulled_models: set[str] = set()
    model_list_available = False
    try:
        response = httpx.get(f"{settings.ollama_base_url.rstrip('/')}/api/tags", timeout=5.0)
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError("Ollama returned an unexpected model list.")
        models = payload.get("models")
        if not isinstance(models, list):
            raise ValueError("Ollama returned an unexpected model list.")
        pulled_models = {
            name
            for entry in models
            if isinstance(entry, dict)
            for name in (entry.get("name") or entry.get("model"),)
            if isinstance(name, str)
        }
        model_list_available = True
        report(True, "Ollama reachable", settings.ollama_base_url)
    except (httpx.HTTPError, ValueError) as exc:
        report(False, "Ollama reachable", str(exc))

    if model_list_available:
        role_models = [
            (role, settings.role_config(role).model)
            for role in ("builder", "critic", "optimizer", "judge", "chat", "embed")
        ]
        missing = [
            f"{role} ({model})"
            for role, model in role_models
            if model not in pulled_models
            and (":" in model or f"{model}:latest" not in pulled_models)
        ]
        report(
            not missing,
            "Required Ollama models",
            "all configured role models are pulled"
            if not missing
            else "not pulled: " + ", ".join(missing),
        )
    else:
        report(False, "Required Ollama models", "cannot check without a model list")

    try:
        settings.runs_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=settings.runs_dir):
            pass
        report(True, "Run directory writable", str(settings.runs_dir))
    except OSError as exc:
        report(False, "Run directory writable", f"{settings.runs_dir}: {exc}")

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.bind((settings.api_host, settings.api_port))
        report(True, "API port available", f"{settings.api_host}:{settings.api_port}")
    except OSError as exc:
        report(False, "API port available", f"{settings.api_host}:{settings.api_port}: {exc}")

    if failed:
        raise typer.Exit(code=1)
    typer.secho("ForgeAI doctor checks passed.", bold=True)


@app.command()
def build(
    brief: str = typer.Argument(..., help="One-paragraph brief describing the agent."),
    docs: str = typer.Option(".", "--docs", "-d", help="Folder of documents."),
    run_id: str = typer.Option("", "--run-id", help="Resume an existing run."),
    auto: bool = typer.Option(False, "--auto", help="Non-interactive mode."),
    builder_model: str | None = typer.Option(None, "--builder-model", help="Builder model."),
    judge_model: str | None = typer.Option(None, "--judge-model", help="Judge model."),
    profile: Literal["dev", "final"] = typer.Option("final", "--profile"),
    no_cache: bool = typer.Option(False, "--no-cache", help="Require a fresh run directory."),
) -> None:
    """Build an agent from a brief and document folder."""
    import shutil
    import time
    import uuid

    from forgeai.llm.factory import create_llm_client
    from forgeai.llm.guard import verify_llm_production_guard
    from forgeai.orchestrator.orchestrator import Orchestrator
    from forgeai.settings import get_settings

    base_settings = get_settings()
    try:
        settings = _settings_with_models(base_settings, builder_model, judge_model)
    except ValueError as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED)
        raise typer.Exit(code=2) from exc
    selected_profile = get_profile(profile)
    actual_run_id = run_id or f"run_{int(time.time())}_{uuid.uuid4().hex[:6]}"
    candidate_dir = settings.runs_dir / actual_run_id
    if no_cache and candidate_dir.exists():
        typer.secho(
            f"Error: --no-cache requires a new run ID; {actual_run_id} already exists.",
            fg=typer.colors.RED,
        )
        raise typer.Exit(code=2)
    run_dir = settings.run_dir(actual_run_id)
    docs_dir = run_dir / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)

    src_docs = Path(docs)
    if src_docs.exists():
        if src_docs.is_dir():
            for f in src_docs.glob("*"):
                if f.is_file():
                    shutil.copy2(f, docs_dir / f.name)
        elif src_docs.is_file():
            shutil.copy2(src_docs, docs_dir / src_docs.name)

    (run_dir / "brief.txt").write_text(brief, encoding="utf-8")

    llm = create_llm_client(settings)
    verify_llm_production_guard(llm)

    orchestrator = Orchestrator(
        run_dir=run_dir,
        llm=llm,
        settings=settings,
        resume=bool(run_id) and not no_cache,
        review_requirements=not auto,
        profile=selected_profile,
        auto_intake=auto,
    )
    (run_dir / "run_config.json").write_text(
        json.dumps(
            {
                "builder_model": settings.role_config("builder").model,
                "judge_model": settings.role_config("judge").model,
                "chat_model": settings.role_config("chat").model,
                "provider": settings.llm_provider,
                "profile": selected_profile.name,
                "cache_enabled": not no_cache,
                "review_requirements": not auto,
                "auto_mode": auto,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    estimated_calls, estimated_seconds = _estimated_work(selected_profile, settings)
    typer.secho(f"\n=== FORGE BUILD: {actual_run_id} ===", bold=True)
    typer.echo(f"Brief: {brief[:120]}...")
    typer.echo(f"Docs folder: {docs}")
    typer.echo(f"Run folder: {run_dir}\n")
    typer.echo(
        f"Profile {selected_profile.name}: score up to {selected_profile.score_case_count} "
        f"cases, {selected_profile.optimizer_rounds} optimizer round(s), "
        f"{selected_profile.judge_positions} judge position(s)."
    )
    typer.echo(
        f"Models: provider={settings.llm_provider}, "
        f"builder={settings.role_config('builder').model}, "
        f"judge={settings.role_config('judge').model}, "
        f"embed={settings.role_config('embed').model}"
    )
    typer.echo(
        f"Estimated work: about {estimated_calls} model calls and "
        f"{math.ceil(estimated_seconds / 60)} minutes, based on recent trace latencies; "
        "generation retries and model load variation can change this."
    )

    async def _execute() -> None:
        trace_path = run_dir / "trace.jsonl"
        starting_calls = _trace_call_count(trace_path)
        started_at = time.monotonic()
        monitor = asyncio.create_task(
            _monitor_progress(
                trace_path,
                starting_calls=starting_calls,
                estimated_calls=estimated_calls,
                started_at=started_at,
            )
        )
        try:
            async for event in orchestrator.run():
                ev = event.event
                data = event.data
                if ev == "stage_started":
                    typer.secho(
                        f"[{data.get('stage', '').upper()}] Started...",
                        fg=typer.colors.CYAN,
                    )
                elif ev == "stage_done":
                    typer.secho(f"[{data.get('stage', '').upper()}] Done", fg=typer.colors.GREEN)
                elif ev == "stage_skipped":
                    typer.secho(
                        f"[{data.get('stage', '').upper()}] Skipped (cached)",
                        fg=typer.colors.YELLOW,
                    )
                elif ev == "stage_failed":
                    typer.secho(
                        f"[{data.get('stage', '').upper()}] FAILED: {data.get('error')}",
                        fg=typer.colors.RED,
                    )
                elif ev == "log":
                    typer.echo(f"  {data.get('msg', '')}")
                elif ev == "run_finished":
                    typer.secho(
                        f"\n[BUILD {str(data.get('status', 'FINISHED')).upper()}] "
                        f"Artifacts written to {run_dir}",
                        bold=True,
                        fg=typer.colors.BRIGHT_GREEN,
                    )
        finally:
            monitor.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await monitor

    asyncio.run(_execute())


@app.command()
def chat(
    agent: str = typer.Argument(..., help="Path to agent_final.json or agent_vN.json."),
    verbose: bool = typer.Option(False, "--verbose", help="Show debug logs."),
) -> None:
    """Chat interactively with a generated agent definition."""
    import asyncio
    from pathlib import Path

    from forgeai.core.models import AgentDefinition
    from forgeai.retrieval.hybrid import HybridRetriever
    from forgeai.runner.chat_runner import ChatRunner
    from forgeai.settings import get_settings

    agent_path = Path(agent)
    if not agent_path.exists():
        typer.secho(f"Error: Agent file not found at {agent_path}", fg=typer.colors.RED)
        raise typer.Exit(code=1)

    settings = get_settings()
    _configure_chat_logging(verbose=verbose, log_level=settings.log_level)
    data = agent_path.read_text()
    agent_def = AgentDefinition.model_validate_json(data)

    run_dir = agent_path.parent
    retriever = HybridRetriever.load(run_dir)
    from forgeai.llm.factory import create_llm_client

    client = create_llm_client(settings)
    runner = ChatRunner(
        definition=agent_def,
        retriever=retriever,
        client=client,
        model=settings.role_config("chat").model,
        role_config=settings.role_config("chat"),
        trace_dir=run_dir,
    )

    typer.secho(f"\n=== FORGE CHAT: {agent_def.name} (v{agent_def.iteration}) ===", bold=True)
    typer.echo(f"Scope: {agent_def.system_prompt[:120]}...")
    typer.echo(f"Active tools: {[t.name for t in agent_def.tools] or 'None'}")
    typer.echo("Type 'exit' or press Ctrl+C to quit.\n")

    async def _loop() -> None:
        while True:
            try:
                user_msg = _prompt_chat_user()
                if user_msg.strip().lower() in ("exit", "quit", "q"):
                    break
                resp = await runner.chat(user_msg)
                contract = resp.contract

                refusal_badge = " [REFUSED]" if contract.refusal_flag else ""
                typer.secho(f"\n{agent_def.name}{refusal_badge}:", bold=True, fg=typer.colors.CYAN)
                typer.echo(contract.answer)

                if contract.tool_calls_made:
                    typer.secho(
                        f"Tools called: {', '.join(contract.tool_calls_made)}",
                        fg=typer.colors.YELLOW,
                    )

                if contract.citations:
                    typer.secho("Citations:", dim=True)
                    for idx, c in enumerate(contract.citations, 1):
                        span_info = f"{c.source_file} ({c.span_start}-{c.span_end})"
                        typer.secho(
                            f'  [{idx}] {span_info}: "{c.text_preview}"',
                            dim=True,
                        )
                typer.echo("")
            except (KeyboardInterrupt, EOFError):
                break

    asyncio.run(_loop())
    typer.echo("\nSession ended.")


@app.command()
def eval(
    run_id: str = typer.Argument(..., help="Run ID to evaluate."),
    builder_model: str | None = typer.Option(None, "--builder-model", help="Builder model."),
    judge_model: str | None = typer.Option(None, "--judge-model", help="Judge model."),
    profile: Literal["dev", "final"] = typer.Option("final", "--profile"),
    label: str = typer.Option("manual_eval", "--label", help="Label for scorecard history."),
) -> None:
    """Re-run evaluation on a completed run."""
    import asyncio
    import json
    import re

    from forgeai.core.models import AgentDefinition, IterationScore, Scorecard
    from forgeai.core.profiles import get_profile, select_profile_cases
    from forgeai.judge.judge_stage import run_judge
    from forgeai.judge.types import JudgeCaseInput, JudgeCitation
    from forgeai.llm.factory import create_llm_client
    from forgeai.llm.guard import verify_llm_production_guard
    from forgeai.retrieval.hybrid import HybridRetriever
    from forgeai.runner.chat_runner import ChatRunner
    from forgeai.settings import get_settings

    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", run_id):
        typer.secho("Error: Invalid run ID.", fg=typer.colors.RED)
        raise typer.Exit(code=2)

    try:
        settings = _settings_with_models(get_settings(), builder_model, judge_model)
    except ValueError as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED)
        raise typer.Exit(code=2) from exc
    selected_profile = get_profile(profile)
    run_dir = settings.runs_dir / run_id
    agent_path = run_dir / "agent_final.json"
    eval_path = run_dir / "evalset.json"
    if not run_dir.is_dir() or not agent_path.is_file() or not eval_path.is_file():
        typer.secho(
            "Error: Run must contain agent_final.json and evalset.json before evaluation.",
            fg=typer.colors.RED,
        )
        raise typer.Exit(code=1)

    async def _evaluate() -> None:
        agent = AgentDefinition.model_validate_json(agent_path.read_text(encoding="utf-8"))
        raw_eval = json.loads(eval_path.read_text(encoding="utf-8"))
        raw_cases = raw_eval.get("cases")
        if not isinstance(raw_cases, list) or not raw_cases:
            raise ValueError("evalset.json must contain a non-empty cases array.")

        selected_cases = select_profile_cases(raw_cases, selected_profile)
        estimated_calls, estimated_seconds = _estimated_eval_work(
            len(selected_cases),
            selected_profile,
            settings,
        )
        typer.echo(
            f"Profile {selected_profile.name}: scoring up to {len(selected_cases)} cases with "
            f"{selected_profile.judge_positions} judge position(s)."
        )
        typer.echo(
            f"Estimated work: about {estimated_calls} model calls and "
            f"{math.ceil(estimated_seconds / 60)} minutes, based on recent trace latencies."
        )
        starting_calls = _trace_call_count(run_dir / "trace.jsonl")
        started_at = time.monotonic()
        progress = asyncio.create_task(
            _monitor_progress(
                run_dir / "trace.jsonl",
                starting_calls=starting_calls,
                estimated_calls=estimated_calls,
                started_at=started_at,
            )
        )
        llm = create_llm_client(settings)
        verify_llm_production_guard(llm)
        retriever = HybridRetriever.load(run_dir)
        runner = ChatRunner(
            definition=agent,
            retriever=retriever,
            client=llm,
            model=settings.role_config("chat").model,
            role_config=settings.role_config("chat"),
            trace_dir=run_dir,
        )
        cases: list[JudgeCaseInput] = []
        citations_by_case: dict[str, list[JudgeCitation]] = {}
        for index, raw_case in enumerate(selected_cases, 1):
            if not isinstance(raw_case, dict):
                raise ValueError(f"Eval case {index} is not an object.")
            case_id = str(raw_case.get("id") or f"case-{index:03d}")
            question = raw_case.get("question")
            if not isinstance(question, str) or not question.strip():
                raise ValueError(f"Eval case {case_id} has no question.")
            raw_expected_tools = raw_case.get("expected_tool_calls", [])
            if not isinstance(raw_expected_tools, list):
                raise ValueError(f"Eval case {case_id} has invalid expected tool calls.")
            expected_tool_calls = [tool for tool in raw_expected_tools if isinstance(tool, str)]
            if len(expected_tool_calls) != len(raw_expected_tools):
                raise ValueError(f"Eval case {case_id} has invalid expected tool calls.")
            retrieved = await retriever.retrieve(
                question,
                client=llm,
                top_k=agent.retrieval.top_k,
                hybrid_alpha=agent.retrieval.hybrid_alpha,
                min_score=agent.retrieval.min_score,
            )
            citations = [
                JudgeCitation(
                    chunk_id=result.chunk.chunk_id,
                    text=result.chunk.text,
                    source_file=result.chunk.source_file,
                    score=result.score,
                )
                for result in retrieved
            ]
            citations_by_case[case_id] = citations
            runner.reset()
            response = await runner.chat(question)
            cited_ids = {citation.chunk_id for citation in response.contract.citations}
            citation_indices = [
                position
                for position, citation in enumerate(citations)
                if citation.chunk_id in cited_ids
            ]
            cases.append(
                JudgeCaseInput(
                    case_id=case_id,
                    question=question,
                    expected_answer=str(raw_case.get("expected_answer", "")),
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
                        for topic in agent.groundability_summary.topics
                        if str(topic.status).upper() != "UNSUPPORTED"
                    ],
                )
            )

        output_dir = run_dir / "evaluation"
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "profile_selection.json").write_text(
            json.dumps(
                {
                    "profile": selected_profile.name,
                    "scored_case_count": len(selected_cases),
                    "full_eval_case_count": len(raw_cases),
                    "case_ids": [case.get("id") for case in selected_cases],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        outputs, calibration = await run_judge(
            cases,
            citations_by_case,
            llm,
            output_dir=output_dir,
            judge_model=settings.judge_model,
            trace_dir=run_dir,
            ci_seed=42,
            judge_positions=selected_profile.judge_positions,
            skip_deterministic_refusals=selected_profile.skip_deterministic_refusals,
        )
        progress.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await progress
        report_data = json.loads((output_dir / "judge_report.json").read_text(encoding="utf-8"))
        summary = report_data["summary"]
        scorecard = Scorecard(
            run_id=run_id,
            final_score=summary["pass_rate"],
            final_mean_score=summary["mean_score"],
            ci_seed=42,
            iterations=[
                IterationScore(
                    iteration=0,
                    score_mean=summary["mean_score"],
                    score_ci_low=summary["pass_rate_ci_low"],
                    score_ci_high=summary["pass_rate_ci_high"],
                    n_cases=summary["n_cases"],
                    n_passed=summary["passed"],
                    pass_rate=summary["pass_rate"],
                    n_failing=summary["failed"],
                    judge_agreement=calibration.pearson_r,
                    judge_unavailable_count=summary["judge_unavailable_count"],
                )
            ],
        )
        (output_dir / "scorecard.json").write_text(
            scorecard.model_dump_json(indent=2), encoding="utf-8"
        )
        evaluation_record = _append_evaluation_record(
            run_dir / "scorecard.json",
            output_dir / "judge_report.json",
            label=label,
        )
        typer.echo(
            f"Evaluated {len(outputs)} cases; pass rate "
            f"{summary['pass_rate']:.4f}, mean case score {summary['mean_score']:.4f}, "
            f"judge unavailable {summary['judge_unavailable_count']}, "
            f"rubric skipped {summary['rubric_skipped_count']}."
        )
        typer.echo(
            f"Scorecard entry: {evaluation_record['label']} "
            f"{evaluation_record['pass_rate']:.4f} "
            f"({evaluation_record['n_passed']}/{evaluation_record['n_cases']})"
        )
        typer.echo(f"Results: {output_dir}")

    try:
        asyncio.run(_evaluate())
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        typer.secho(f"Error: Evaluation failed: {exc}", fg=typer.colors.RED)
        raise typer.Exit(code=1) from exc


@app.command()
def report(
    run_id: str = typer.Argument(..., help="Run ID to report on."),
) -> None:
    """Generate a report for a run."""
    import json
    import re

    from forgeai.core.models import AgentDefinition, Scorecard
    from forgeai.orchestrator.reporter import generate_markdown_report
    from forgeai.settings import get_settings

    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", run_id):
        typer.secho("Error: Invalid run ID.", fg=typer.colors.RED)
        raise typer.Exit(code=2)
    settings = get_settings()
    run_dir = settings.runs_dir / run_id
    agent_path = run_dir / "agent_final.json"
    if not run_dir.is_dir() or not agent_path.is_file():
        typer.secho("Error: Run or final agent artifact was not found.", fg=typer.colors.RED)
        raise typer.Exit(code=1)

    try:
        agent = AgentDefinition.model_validate_json(agent_path.read_text(encoding="utf-8"))
        evaluation_dir = run_dir / "evaluation"
        scorecard_path = evaluation_dir / "scorecard.json"
        if not scorecard_path.exists():
            scorecard_path = run_dir / "scorecard.json"
        scorecard = (
            Scorecard.model_validate_json(scorecard_path.read_text(encoding="utf-8"))
            if scorecard_path.exists()
            else None
        )
        judge_path = evaluation_dir / "judge_report.json"
        if not judge_path.exists():
            judge_path = run_dir / "judge_report.json"
        judge_data = (
            json.loads(judge_path.read_text(encoding="utf-8")) if judge_path.exists() else None
        )
        changelog_path = run_dir / "optimizer_changelog.json"
        changelog = (
            json.loads(changelog_path.read_text(encoding="utf-8"))
            if changelog_path.exists()
            else []
        )
        run_config_path = run_dir / "run_config.json"
        run_config = (
            json.loads(run_config_path.read_text(encoding="utf-8"))
            if run_config_path.exists()
            else {}
        )
        markdown = generate_markdown_report(
            run_dir,
            agent.name,
            scorecard=scorecard,
            judge_data=judge_data,
            changelog_data=changelog,
            builder_model=run_config.get("builder_model", settings.role_config("builder").model),
            judge_model=run_config.get("judge_model", settings.role_config("judge").model),
        )
        report_path = run_dir / "report.md"
        report_path.write_text(markdown, encoding="utf-8")
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        typer.secho(f"Error: Report generation failed: {exc}", fg=typer.colors.RED)
        raise typer.Exit(code=1) from exc

    typer.echo(f"Report written to {report_path}")


if __name__ == "__main__":
    app()
