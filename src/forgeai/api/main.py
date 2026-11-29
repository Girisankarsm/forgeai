"""
Production-grade FastAPI application for ForgeAI.
All data is read from and written to runs/<run_id>/ on disk.
Zero mock data, zero canned loops.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import re
import shutil
import time
import uuid
from collections.abc import AsyncIterator, Awaitable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal, cast

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field, ValidationError
from sse_starlette.sse import EventSourceResponse

from forgeai.core.models import AgentDefinition, Requirements, RunState
from forgeai.llm.base import LLMClient, Message
from forgeai.llm.budget import BudgetExhausted, BudgetedLLMClient
from forgeai.llm.factory import create_llm_client
from forgeai.llm.guard import verify_llm_production_guard
from forgeai.llm.ollama import OllamaClient
from forgeai.orchestrator.orchestrator import Orchestrator, mark_budget_exhausted
from forgeai.retrieval.hybrid import HybridRetriever
from forgeai.runner.chat_runner import ChatRunner
from forgeai.settings import Settings, get_settings, validate_model_families
from forgeai.stages.intake import (
    IntakeQuestion,
    apply_answers,
    build_docs_summary,
    generate_questions,
    write_intake_dialogue,
)

log = logging.getLogger(__name__)


def _create_llm_client(settings: Settings) -> LLMClient:
    if settings.llm_provider == "ollama":
        return OllamaClient(
            base_url=settings.ollama_base_url,
            timeout=settings.request_timeout,
        )
    return create_llm_client(settings)


async def _close_llm_client(client: LLMClient) -> None:
    close = getattr(client, "aclose", None)
    if callable(close):
        result = close()
        if inspect.isawaitable(result):
            await cast(Awaitable[None], result)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    get_settings()
    yield


app = FastAPI(title="ForgeAI API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_ACTIVE_STREAMS: dict[str, asyncio.Queue[dict[str, Any]]] = {}
_ACTIVE_TASKS: dict[str, asyncio.Task[None]] = {}
_CHAT_RUNNERS: dict[str, ChatRunner] = {}
_CHAT_SESSIONS: dict[str, list[dict[str, Any]]] = {}
RUN_STALE_AFTER_SECONDS = 300


class ChatRequest(BaseModel):
    message: str
    session_id: str = "default"


class IntakeAnswersRequest(BaseModel):
    run_id: str
    answers: dict[str, str] = Field(default_factory=dict)
    skipped: bool = False


def _run_path(run_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", run_id):
        raise HTTPException(status_code=404, detail="Run not found")
    return get_settings().runs_dir / run_id


def _configured_budget(config: dict[str, Any], settings: Settings) -> int:
    budget = config.get("budget_tokens")
    if isinstance(budget, int) and not isinstance(budget, bool) and budget >= 1000:
        return budget
    return settings.default_token_budget


def _run_has_stale_activity(run_id: str, run_dir: Path) -> bool:
    task = _ACTIVE_TASKS.get(run_id)
    if task is not None and not task.done():
        return False

    trace_path = run_dir / "trace.jsonl"
    activity_path = trace_path if trace_path.exists() else run_dir / "run_state.json"
    try:
        last_activity = activity_path.stat().st_mtime
    except OSError:
        return False
    return time.time() - last_activity > RUN_STALE_AFTER_SECONDS


def _optimizer_failure_categories(run_dir: Path) -> dict[str, str]:
    path = run_dir / "optimizer_changelog.json"
    if not path.exists():
        return {}
    try:
        changes = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        log.warning("Invalid optimizer changelog for %s", run_dir.name)
        return {}
    if not isinstance(changes, list):
        return {}

    valid_categories = {
        "retrieval_miss",
        "prompt_defect",
        "hallucination",
        "wrong_refusal",
        "tool_error",
        "other",
    }
    categories_by_case: dict[str, str] = {}
    operation_categories = {
        "set_top_k": "retrieval_miss",
        "set_chunk_size": "hallucination",
        "tighten_refusal_policy": "wrong_refusal",
    }
    for change in changes:
        if not isinstance(change, dict):
            continue
        category_counts = change.get("per_category_failures")
        categories = (
            [key for key, count in category_counts.items() if key in valid_categories and count]
            if isinstance(category_counts, dict)
            else []
        )
        patches = change.get("patches")
        patch_targets: set[str] = set()
        if isinstance(patches, list):
            for patch in patches:
                if not isinstance(patch, dict):
                    continue
                targets = patch.get("targets_failure_ids")
                if not isinstance(targets, list):
                    continue
                targets = [case_id for case_id in targets if isinstance(case_id, str)]
                patch_targets.update(targets)
                category = operation_categories.get(patch.get("op"))
                if category is None:
                    rationale = patch.get("rationale", "")
                    if isinstance(rationale, str):
                        category = next(
                            (item for item in categories if item.replace("_", " ") in rationale.lower()),
                            None,
                        )
                if category is None and len(categories) == 1:
                    category = categories[0]
                if category:
                    for case_id in targets:
                        categories_by_case[case_id] = category

        if len(categories) == 1:
            category = categories[0]
            remaining_ids = set(change.get("failure_ids_addressed", []))
            skipped = change.get("failure_ids_skipped")
            if isinstance(skipped, dict):
                remaining_ids.update(skipped)
            for case_id in remaining_ids - patch_targets:
                if isinstance(case_id, str):
                    categories_by_case[case_id] = category

    return categories_by_case


def _get_queue(run_id: str) -> asyncio.Queue[dict[str, Any]]:
    if run_id not in _ACTIVE_STREAMS:
        _ACTIVE_STREAMS[run_id] = asyncio.Queue()
    return _ACTIVE_STREAMS[run_id]


async def _emit_event(
    run_id: str,
    event_type: str,
    data: dict[str, Any],
    *,
    event_id: str | None = None,
) -> None:
    queue = _get_queue(run_id)
    await queue.put(
        {
            "id": event_id or str(time.time()),
            "event": event_type,
            "data": json.dumps(data) if not isinstance(data, str) else data,
        }
    )


@app.api_route("/", methods=["GET", "HEAD"])
async def root(request: Request) -> Any:
    """Root endpoint providing service status or redirecting browser to UI."""
    accept = request.headers.get("accept", "")
    web_base_url = get_settings().web_base_url
    if "text/html" in accept and "application/json" not in accept:
        return RedirectResponse(url=web_base_url, status_code=307)
    return {
        "status": "online",
        "service": "ForgeAI API",
        "docs": "/docs",
        "health": "/api/health",
        "web_ui": web_base_url,
    }


@app.get("/api/health")
async def health_check() -> dict[str, str]:
    return {"status": "ok", "version": "1.0.0"}


@app.get("/api/config")
async def public_config() -> dict[str, Any]:
    settings = get_settings()
    return {
        "builder_model": settings.default_model,
        "judge_model": settings.judge_model,
        "available_models": settings.available_models,
        "budget_tokens": settings.default_token_budget,
        "max_rounds": settings.max_optimizer_iterations,
    }


# ---------------------------------------------------------------------------
# Runs CRUD & Filesystem endpoints
# ---------------------------------------------------------------------------


@app.get("/api/runs")
async def list_runs() -> list[dict[str, Any]]:
    """List all real runs found in the runs/ folder."""
    settings = get_settings()
    runs_dir = settings.runs_dir
    if not runs_dir.exists():
        return []

    results = []
    for d in sorted(runs_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not d.is_dir() or not d.name.startswith(("run_", "demo_")):
            continue

        state_path = d / "run_state.json"
        scorecard_path = d / "scorecard.json"
        agent_path = d / "agent_final.json"
        if not agent_path.exists():
            v_agents = sorted(d.glob("agent_v*.json"))
            if v_agents:
                agent_path = v_agents[-1]

        score = 0.0
        if scorecard_path.exists():
            try:
                sc = json.loads(scorecard_path.read_text(encoding="utf-8"))
                iterations = sc.get("iterations", [])
                if iterations:
                    final_iteration = iterations[-1]
                    n_cases = final_iteration.get("n_cases", 0)
                    n_passed = final_iteration.get("n_passed", 0)
                    score = n_passed / n_cases if n_cases else 0.0
                else:
                    score = sc.get("final_score", 0.0)
            except Exception:
                pass

        status = "interrupted"
        builder_model = settings.default_model
        judge_model = settings.judge_model
        brief = ""

        if state_path.exists():
            try:
                status = RunState.model_validate_json(state_path.read_text(encoding="utf-8")).status
            except (OSError, ValueError) as exc:
                log.error("Invalid run state for %s: %s", d.name, exc)
                raise HTTPException(
                    status_code=500, detail=f"Run state for {d.name} is invalid."
                ) from exc

        req_path = d / "requirements.json"
        if req_path.exists():
            try:
                req = json.loads(req_path.read_text(encoding="utf-8"))
                brief = req.get("scope", "")
            except Exception:
                pass

        results.append(
            {
                "id": d.name,
                "brief": brief or f"ForgeAI Run {d.name}",
                "date": time.strftime("%Y-%m-%d %H:%M", time.localtime(d.stat().st_mtime)),
                "builderModel": builder_model,
                "judgeModel": judge_model,
                "score": score,
                "status": status,
                "hasAgent": agent_path.exists(),
            }
        )

    return results


@app.post("/api/runs")
async def create_run(
    brief: str = Form(...),
    builder_model: str | None = Form(None),
    judge_model: str | None = Form(None),
    budget_tokens: int | None = Form(None),
    max_rounds: int | None = Form(None),
    review_requirements: bool = Form(False),
    files: Annotated[list[UploadFile] | None, File()] = None,
) -> dict[str, Any]:
    """Create a new run folder on disk and kick off real background execution."""
    base_settings = get_settings()
    selected_builder_model = builder_model or base_settings.default_model
    selected_judge_model = judge_model or base_settings.judge_model
    try:
        validate_model_families(selected_builder_model, selected_judge_model)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    selected_budget = (
        budget_tokens if budget_tokens is not None else base_settings.default_token_budget
    )
    selected_rounds = (
        max_rounds if max_rounds is not None else base_settings.max_optimizer_iterations
    )
    if not 1 <= selected_rounds <= 3:
        raise HTTPException(status_code=422, detail="max_rounds must be between 1 and 3")
    if selected_budget < 1000:
        raise HTTPException(status_code=422, detail="Token budget must be at least 1,000.")
    settings_updates: dict[str, Any] = {
        "default_model": selected_builder_model,
        "judge_model": selected_judge_model,
        "max_optimizer_iterations": selected_rounds,
        "default_token_budget": selected_budget,
    }
    if builder_model is not None:
        settings_updates["chat_model"] = None
    settings = base_settings.model_copy(update=settings_updates)
    run_id = f"run_{int(time.time())}_{uuid.uuid4().hex[:6]}"
    run_dir = settings.run_dir(run_id)
    docs_dir = run_dir / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)

    # Save uploaded files to disk — deduplicate by stem (base name without .pdf suffix)
    seen_stems: set[str] = set()
    duplicate_files: list[str] = []
    for f in files or []:
        if f.filename:
            fname = Path(f.filename).name
            # Treat "foo.md" and "foo.md.pdf" as the same document
            stem = fname
            if stem.endswith(".pdf"):
                stem = stem[:-4]  # strip .pdf → "foo.md"
            normalized_stem = stem.casefold()
            if normalized_stem in seen_stems:
                duplicate_files.append(f.filename)
                continue
            seen_stems.add(normalized_stem)
            dest = docs_dir / fname
            with dest.open("wb") as buffer:
                shutil.copyfileobj(f.file, buffer)
    if duplicate_files:
        shutil.rmtree(run_dir)
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Duplicate documents were uploaded. Remove duplicates and try again.",
                "files": duplicate_files,
            },
        )

    # Save initial brief.txt
    (run_dir / "brief.txt").write_text(brief, encoding="utf-8")
    (run_dir / "run_config.json").write_text(
        json.dumps(
            {
                "builder_model": selected_builder_model,
                "judge_model": selected_judge_model,
                "chat_model": settings.role_config("chat").model,
                "provider": settings.llm_provider,
                "budget_tokens": selected_budget,
                "max_rounds": selected_rounds,
                "review_requirements": review_requirements,
                "auto_mode": False,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    run_state = RunState(run_id=run_id, budget_tokens=selected_budget)
    (run_dir / "run_state.json").write_text(
        run_state.model_dump_json(indent=2),
        encoding="utf-8",
    )

    # Initialize LLM Client with guard
    llm = _create_llm_client(settings)
    verify_llm_production_guard(llm)

    # Launch background orchestrator task
    orchestrator = Orchestrator(
        run_dir=run_dir,
        llm=llm,
        settings=settings,
        resume=True,
        review_requirements=review_requirements,
    )

    async def _execute_pipeline() -> None:
        try:
            async for event in orchestrator.run():
                await _emit_event(
                    run_id,
                    event.event,
                    event.data,
                    event_id=str(event.timestamp),
                )
        except Exception as exc:
            log.exception("Pipeline execution failed for %s", run_id)
            await _emit_event(run_id, "stage_failed", {"error": str(exc)})

    task = asyncio.create_task(_execute_pipeline())
    _ACTIVE_TASKS[run_id] = task

    return {
        "run_id": run_id,
        "status": "running",
        "message": f"Run {run_id} initiated successfully",
        "stream_url": f"/api/runs/{run_id}/events",
        "duplicate_files_skipped": duplicate_files,
    }


@app.post("/api/intake/questions")
async def start_intake_interview(
    brief: str = Form(...),
    builder_model: str | None = Form(None),
    judge_model: str | None = Form(None),
    budget_tokens: int | None = Form(None),
    max_rounds: int | None = Form(None),
    review_requirements: bool = Form(False),
    files: Annotated[list[UploadFile] | None, File()] = None,
) -> dict[str, Any]:
    """Create a waiting run and return the shared intake questions."""
    base_settings = get_settings()
    selected_builder_model = builder_model or base_settings.default_model
    selected_judge_model = judge_model or base_settings.judge_model
    try:
        validate_model_families(selected_builder_model, selected_judge_model)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    selected_budget = (
        budget_tokens if budget_tokens is not None else base_settings.default_token_budget
    )
    selected_rounds = (
        max_rounds if max_rounds is not None else base_settings.max_optimizer_iterations
    )
    if selected_budget < 1000:
        raise HTTPException(status_code=422, detail="Token budget must be at least 1,000.")
    if not 1 <= selected_rounds <= 3:
        raise HTTPException(status_code=422, detail="max_rounds must be between 1 and 3")

    settings_updates: dict[str, Any] = {
        "default_model": selected_builder_model,
        "judge_model": selected_judge_model,
        "max_optimizer_iterations": selected_rounds,
        "default_token_budget": selected_budget,
    }
    if builder_model is not None:
        settings_updates["chat_model"] = None
    settings = base_settings.model_copy(update=settings_updates)
    run_id = f"run_{int(time.time())}_{uuid.uuid4().hex[:6]}"
    run_dir = settings.run_dir(run_id)
    docs_dir = run_dir / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)

    seen_stems: set[str] = set()
    duplicate_files: list[str] = []
    for uploaded in files or []:
        if not uploaded.filename:
            continue
        filename = Path(uploaded.filename).name
        stem = filename[:-4] if filename.endswith(".pdf") else filename
        normalized_stem = stem.casefold()
        if normalized_stem in seen_stems:
            duplicate_files.append(uploaded.filename)
            continue
        seen_stems.add(normalized_stem)
        with (docs_dir / filename).open("wb") as target:
            shutil.copyfileobj(uploaded.file, target)
    if duplicate_files:
        shutil.rmtree(run_dir)
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Duplicate documents were uploaded. Remove duplicates and try again.",
                "files": duplicate_files,
            },
        )

    (run_dir / "brief.txt").write_text(brief, encoding="utf-8")
    (run_dir / "run_config.json").write_text(
        json.dumps(
            {
                "builder_model": selected_builder_model,
                "judge_model": selected_judge_model,
                "chat_model": settings.role_config("chat").model,
                "provider": settings.llm_provider,
                "budget_tokens": selected_budget,
                "max_rounds": selected_rounds,
                "review_requirements": review_requirements,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    run_state = RunState(run_id=run_id, budget_tokens=selected_budget).model_dump(mode="json")
    run_state["status"] = "paused"
    run_state["stage"] = "intake_waiting"
    run_state["current_stage"] = "intake_waiting"
    (run_dir / "run_state.json").write_text(json.dumps(run_state, indent=2), encoding="utf-8")

    llm = _create_llm_client(settings)
    verify_llm_production_guard(llm)
    budgeted_llm = BudgetedLLMClient(llm, selected_budget, run_dir)
    try:
        docs_summary = build_docs_summary(docs_dir)
        (run_dir / "intake_docs_summary.txt").write_text(docs_summary, encoding="utf-8")
        questions = await generate_questions(
            brief,
            docs_summary,
            client=budgeted_llm,
            settings=settings,
            run_dir=run_dir,
        )
        write_intake_dialogue(run_dir, questions, {}, "user")
    except BudgetExhausted:
        state = RunState.model_validate_json(
            (run_dir / "run_state.json").read_text(encoding="utf-8")
        )
        mark_budget_exhausted(run_dir, state, "intake", budgeted_llm, settings)
        write_intake_dialogue(run_dir, [], {}, "user")
        return {
            "run_id": run_id,
            "status": "completed_with_warnings",
            "reason": "budget_exhausted",
            "questions": [],
            "duplicate_files_skipped": duplicate_files,
        }
    finally:
        await _close_llm_client(llm)

    return {
        "run_id": run_id,
        "status": "intake_waiting",
        "questions": [question.model_dump() for question in questions[:5]],
        "duplicate_files_skipped": duplicate_files,
    }


@app.get("/api/runs/{run_id}/intake")
async def get_intake_interview(run_id: str) -> dict[str, Any]:
    run_dir = _run_path(run_id)
    state_path = run_dir / "run_state.json"
    dialogue_path = run_dir / "intake_dialogue.json"
    if not state_path.is_file() or not dialogue_path.is_file():
        raise HTTPException(status_code=404, detail="Intake interview not found.")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    if state.get("current_stage") != "intake_waiting":
        raise HTTPException(status_code=409, detail="This run is no longer waiting for intake.")
    dialogue = json.loads(dialogue_path.read_text(encoding="utf-8"))
    return {
        "run_id": run_id,
        "questions": dialogue.get("questions", [])[:5],
        "status": "intake_waiting",
    }


@app.post("/api/intake/answers")
async def submit_intake_answers(request: IntakeAnswersRequest) -> dict[str, str]:
    run_id = request.run_id
    run_dir = _run_path(run_id)
    state_path = run_dir / "run_state.json"
    dialogue_path = run_dir / "intake_dialogue.json"
    if not state_path.is_file() or not dialogue_path.is_file():
        raise HTTPException(status_code=404, detail=f"Intake interview for {run_id} not found.")
    state_data = json.loads(state_path.read_text(encoding="utf-8"))
    if state_data.get("current_stage") != "intake_waiting":
        raise HTTPException(status_code=409, detail="This run is not waiting for intake answers.")

    dialogue_data = json.loads(dialogue_path.read_text(encoding="utf-8"))
    questions = [
        IntakeQuestion.model_validate(item) for item in dialogue_data.get("questions", [])[:5]
    ]
    answers = {
        question.id: (
            question.default
            if request.skipped or not request.answers.get(question.id, "").strip()
            else request.answers[question.id].strip()
        )
        for question in questions
    }
    source: Literal["user", "auto_default"] = "auto_default" if request.skipped else "user"

    settings = get_settings()
    config_path = run_dir / "run_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    settings = settings.model_copy(
        update={
            "default_model": config.get("builder_model", settings.default_model),
            "judge_model": config.get("judge_model", settings.judge_model),
            "max_optimizer_iterations": config.get("max_rounds", settings.max_optimizer_iterations),
            "default_token_budget": _configured_budget(config, settings),
            "llm_provider": config.get("provider", settings.llm_provider),
        }
    )
    brief = (run_dir / "brief.txt").read_text(encoding="utf-8")
    summary_path = run_dir / "intake_docs_summary.txt"
    docs_summary = (
        summary_path.read_text(encoding="utf-8")
        if summary_path.is_file()
        else build_docs_summary(run_dir / "docs")
    )
    llm = _create_llm_client(settings)
    verify_llm_production_guard(llm)
    budgeted_llm = BudgetedLLMClient(
        llm,
        _configured_budget(config, settings),
        run_dir,
    )
    try:
        write_intake_dialogue(run_dir, questions, answers, source)
        await apply_answers(
            brief,
            docs_summary,
            questions,
            answers,
            source,
            client=budgeted_llm,
            settings=settings,
            run_dir=run_dir,
        )
    except BudgetExhausted:
        state = RunState.model_validate(state_data)
        mark_budget_exhausted(run_dir, state, "intake", budgeted_llm, settings)
        return {
            "run_id": run_id,
            "status": "completed_with_warnings",
            "message": "Run stopped because its token budget was exhausted during intake.",
            "stream_url": f"/api/runs/{run_id}/events",
        }
    finally:
        await _close_llm_client(llm)

    state_data["status"] = "queued"
    state_data["stage"] = "intake"
    state_data["current_stage"] = "intake"
    state_path.write_text(json.dumps(state_data, indent=2), encoding="utf-8")

    llm = _create_llm_client(settings)
    verify_llm_production_guard(llm)
    orchestrator = Orchestrator(
        run_dir=run_dir,
        llm=llm,
        settings=settings,
        resume=True,
        review_requirements=bool(config.get("review_requirements", False)),
    )

    async def _execute_intake_pipeline() -> None:
        try:
            async for event in orchestrator.run():
                await _emit_event(
                    run_id,
                    event.event,
                    event.data,
                    event_id=str(event.timestamp),
                )
        except Exception as exc:
            log.exception("Intake pipeline execution failed for %s", run_id)
            await _emit_event(run_id, "stage_failed", {"error": str(exc)})
        finally:
            await _close_llm_client(llm)

    _ACTIVE_TASKS[run_id] = asyncio.create_task(_execute_intake_pipeline())
    return {
        "run_id": run_id,
        "status": "running",
        "message": f"Run {run_id} resumed after intake.",
        "stream_url": f"/api/runs/{run_id}/events",
    }


# ---------------------------------------------------------------------------
# SSE Event Stream
# ---------------------------------------------------------------------------


@app.get("/api/runs/{run_id}/events")
async def stream_events(
    run_id: str,
    request: Request,
    since: float | None = Query(default=None),
) -> EventSourceResponse:
    run_dir = _run_path(run_id)
    last_event_id = request.headers.get("last-event-id")
    since_ts = since
    if last_event_id:
        try:
            since_ts = float(last_event_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid Last-Event-ID header.") from exc

    queue = _get_queue(run_id)

    async def event_generator() -> AsyncIterator[dict[str, str]]:
        replayed_through = since_ts or 0.0
        replayed_terminal = False
        trace_path = run_dir / "trace.jsonl"
        if trace_path.exists():
            try:
                for line in trace_path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    entry = json.loads(line)
                    ts = float(entry.get("timestamp", 0.0))
                    replayed_through = max(replayed_through, ts)
                    if since_ts is None or ts > since_ts:
                        evt_name = entry.get("event") or entry.get("stage") or "log"
                        evt_data = entry.get("data") if "data" in entry else entry
                        yield {
                            "id": str(entry.get("id", entry.get("ts", ts))),
                            "event": evt_name,
                            "data": json.dumps(evt_data)
                            if not isinstance(evt_data, str)
                            else evt_data,
                        }
                        if evt_name in ("run_finished", "complete"):
                            replayed_terminal = True
            except Exception as e:
                log.warning("Failed to replay trace events for %s: %s", run_id, e)

        if replayed_terminal:
            return

        state_path = run_dir / "run_state.json"
        if state_path.exists():
            state = json.loads(state_path.read_text(encoding="utf-8"))
            stage_states = state.get("stages", [])
            terminal_statuses = {
                "completed",
                "completed_with_warnings",
                "failed",
                "cancelled",
                "interrupted",
            }
            is_terminal = (
                state.get("status") in terminal_statuses
                or bool(state.get("blocked"))
                or (
                    bool(stage_states)
                    and all(stage.get("status") in ("done", "skipped") for stage in stage_states)
                )
            )
            if is_terminal and (run_id not in _ACTIVE_TASKS or _ACTIVE_TASKS[run_id].done()):
                yield {
                    "id": str(time.time()),
                    "event": "run_finished",
                    "data": json.dumps(
                        {
                            "status": state.get("status", "interrupted"),
                            "failed_stage": state.get("failed_stage"),
                            "failed_reason_code": state.get("failed_reason_code"),
                            "failed_reason": state.get("failed_reason"),
                        }
                    ),
                }
                return

        active_task = _ACTIVE_TASKS.get(run_id)
        if (active_task is None or active_task.done()) and (
            (run_dir / "agent_final.json").exists() or (run_dir / "scorecard.json").exists()
        ):
            return

        while True:
            item = await queue.get()
            if "id" not in item:
                item["id"] = str(time.time())
            try:
                if float(item["id"]) <= replayed_through:
                    continue
            except (ValueError, TypeError):
                log.warning("Discarding SSE event with invalid ID for %s", run_id)
                continue
            yield item
            if item.get("event") in ("run_finished", "run_cancelled", "complete"):
                break

    return EventSourceResponse(event_generator())


# ---------------------------------------------------------------------------
# Run Artifact Getters
# ---------------------------------------------------------------------------


@app.get("/api/runs/{run_id}")
async def get_run(run_id: str) -> dict[str, Any]:
    run_dir = _run_path(run_id)
    if not run_dir.exists():
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found on disk")

    state_path = run_dir / "run_state.json"
    state: dict[str, Any] = (
        json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    )

    docs_dir = run_dir / "docs"
    files = [f.name for f in docs_dir.iterdir() if f.is_file()] if docs_dir.exists() else []

    raw_stages: list[dict[str, Any]] = state.get("stages", [])
    status = state.get("status", "queued")
    if status == "running" and _run_has_stale_activity(run_id, run_dir):
        status = "interrupted"
        state = {**state, "status": status, "interrupted": True}
    failed_stage = state.get("failed_stage")
    failed_reason_code = state.get("failed_reason_code")
    failed_reason = state.get("failed_reason")

    # Enrich the stages list with explicit statuses for the UI
    stages_out = [
        {
            "name": s.get("name"),
            "status": s.get("status", "pending"),
            "error": s.get("error"),
            "error_code": s.get("error_code"),
            "degradation_reason": s.get("degradation_reason"),
        }
        for s in raw_stages
    ]

    # Agent name from agent_v0.json or agent_final.json
    agent_name: str | None = None
    for agent_file in ("agent_v0.json", "agent_final.json"):
        agent_path = run_dir / agent_file
        if agent_path.exists():
            try:
                agent_data = json.loads(agent_path.read_text(encoding="utf-8"))
                agent_name = agent_data.get("name") or agent_data.get("agent_name")
                if agent_name:
                    break
            except (json.JSONDecodeError, OSError):
                pass

    has_agent = (run_dir / "agent_final.json").exists()
    approval_path = run_dir / "approval.json"
    approved = False
    if approval_path.exists():
        try:
            approval = json.loads(approval_path.read_text(encoding="utf-8"))
            approved = (
                approval.get("event") == "human_approval"
                and approval.get("reviewer") == "human"
                and isinstance(approval.get("approved_at"), (int, float))
            )
        except (json.JSONDecodeError, OSError):
            log.warning("Invalid approval record for run %s", run_id)

    settings = get_settings()
    config_path = run_dir / "run_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    if not isinstance(config, dict):
        config = {}
    dialogue: dict[str, Any] = {}
    dialogue_path = run_dir / "intake_dialogue.json"
    if dialogue_path.exists():
        try:
            dialogue_data = json.loads(dialogue_path.read_text(encoding="utf-8"))
            if isinstance(dialogue_data, dict):
                dialogue = dialogue_data
        except (json.JSONDecodeError, OSError):
            log.warning("Invalid intake dialogue for run %s", run_id)
    questions = dialogue.get("questions")
    intake_source = dialogue.get("source")
    return {
        "run_id": run_id,
        "state": state,
        "stages": stages_out,
        "files": files,
        "status": status,
        "failed_stage": failed_stage,
        "failed_reason_code": failed_reason_code,
        "failed_reason": failed_reason,
        "agent_name": agent_name,
        "hasAgent": has_agent,
        "approved": approved,
        "budget_tokens": _configured_budget(config, settings),
        "budget_exhausted": state.get("budget_exhausted") is True,
        "budget_exhausted_stage": state.get("budget_exhausted_stage"),
        "completion_reason": state.get("completion_reason"),
        "tokens_used": (
            int(state.get("total_prompt_tokens", 0) or 0)
            + int(state.get("total_completion_tokens", 0) or 0)
        ),
        "max_rounds": config.get("max_rounds", settings.max_optimizer_iterations),
        "review_requirements": config.get("review_requirements", False) is True,
        "auto_mode": config.get("auto_mode", False) is True,
        "intake_source": (
            intake_source
            if isinstance(intake_source, str) and intake_source in {"user", "auto_default"}
            else None
        ),
        "intake_question_count": len(questions) if isinstance(questions, list) else 0,
        "intake_questions": questions if isinstance(questions, list) else [],
        "intake_answers": (
            dialogue.get("answers") if isinstance(dialogue.get("answers"), dict) else {}
        ),
    }


@app.post("/api/runs/{run_id}/approve")
async def approve_run_checkpoint(run_id: str) -> dict[str, str]:
    run_dir = _run_path(run_id)
    if not run_dir.exists():
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")
    state_path = run_dir / "run_state.json"
    if not state_path.exists():
        raise HTTPException(status_code=409, detail="Run is not paused for approval.")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    if not state.get("paused_at_checkpoint") or state.get("approved"):
        raise HTTPException(status_code=409, detail="Run is not paused for approval.")

    approval_file = run_dir / "approval.json"
    approval = {
        "event": "human_approval",
        "approved_at": time.time(),
        "reviewer": "human",
    }
    approval_file.write_text(json.dumps(approval, indent=2), encoding="utf-8")
    state["approved"] = True
    state["paused_at_checkpoint"] = False
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    with (run_dir / "trace.jsonl").open("a", encoding="utf-8") as trace:
        trace.write(
            json.dumps(
                {
                    "timestamp": approval["approved_at"],
                    "event": "human_approval",
                    "role": "builder",
                    "data": {"reviewer": "human"},
                }
            )
            + "\n"
        )
    await _emit_event(run_id, "checkpoint_resumed", {"approved_by": "human"})
    return {"status": "approved", "run_id": run_id}


@app.post("/api/runs/{run_id}/cancel")
async def cancel_run(run_id: str) -> dict[str, str]:
    run_dir = _run_path(run_id)
    if not run_dir.exists():
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")

    (run_dir / "cancelled.flag").write_text("cancelled", encoding="utf-8")
    state_path = run_dir / "run_state.json"
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
    else:
        state = {"run_id": run_id, "stages": []}
    for stage in state.get("stages", []):
        if stage.get("status") == "running":
            stage["status"] = "pending"
    state.update(
        {
            "cancelled": True,
            "status": "cancelled",
            "failed_reason_code": "user_cancelled",
            "failed_reason": "Run cancelled by user.",
        }
    )
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    if run_id in _ACTIVE_TASKS:
        _ACTIVE_TASKS[run_id].cancel()
    await _emit_event(
        run_id,
        "run_cancelled",
        {
            "run_id": run_id,
            "status": "cancelled",
            "reason_code": "user_cancelled",
            "message": "Run cancelled by user.",
        },
    )
    return {"status": "cancelled", "run_id": run_id}


@app.post("/api/runs/{run_id}/retry")
async def retry_run_from_stage(run_id: str, from_stage: str | None = None) -> dict[str, str]:
    """Retry a failed run from the given stage (or the first failed stage)."""
    settings = get_settings()
    run_dir = _run_path(run_id)
    if not run_dir.exists():
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")
    if run_id in _ACTIVE_TASKS and not _ACTIVE_TASKS[run_id].done():
        raise HTTPException(status_code=409, detail="Run is already active.")

    state_path = run_dir / "run_state.json"
    if not state_path.exists():
        raise HTTPException(status_code=409, detail="Run has no state to retry.")
    state: dict[str, Any] = json.loads(state_path.read_text(encoding="utf-8"))

    # Determine which stage to retry from
    stages: list[dict[str, Any]] = state.get("stages", [])
    retry_from = from_stage
    if not retry_from:
        for s in stages:
            if s.get("status") == "failed":
                retry_from = s.get("name")
                break
    if not retry_from:
        raise HTTPException(status_code=409, detail="No failed stage found to retry from.")

    # Reset state: clear blocked flag, reset the failed stage + all subsequent stages
    state["blocked"] = False
    state["warn"] = False
    state["cancelled"] = False
    state["status"] = "queued"
    state["failed_reason_code"] = None
    state["failed_reason"] = None
    found = False
    for s in stages:
        if s.get("name") == retry_from:
            found = True
        if found:
            s["status"] = "pending"
            s["error"] = None

    if not found:
        raise HTTPException(status_code=404, detail=f"Stage '{retry_from}' not found in run.")

    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    (run_dir / "cancelled.flag").unlink(missing_ok=True)

    # Resume the pipeline
    config_path = run_dir / "run_config.json"
    config: dict[str, Any] = {}
    if config_path.exists():
        config_data = json.loads(config_path.read_text(encoding="utf-8"))
        if isinstance(config_data, dict):
            config = config_data
    max_rounds = config.get("max_rounds", settings.max_optimizer_iterations)
    if not isinstance(max_rounds, int) or isinstance(max_rounds, bool) or not 1 <= max_rounds <= 3:
        max_rounds = settings.max_optimizer_iterations
    retry_settings = settings.model_copy(
        update={
            "default_model": config.get("builder_model", settings.default_model),
            "judge_model": config.get("judge_model", settings.judge_model),
            "max_optimizer_iterations": max_rounds,
            "default_token_budget": _configured_budget(config, settings),
        }
    )
    llm = _create_llm_client(settings)
    verify_llm_production_guard(llm)

    orchestrator = Orchestrator(
        run_dir=run_dir,
        llm=llm,
        settings=retry_settings,
        resume=True,
        review_requirements=config.get("review_requirements", False),
    )

    async def _execute_retry() -> None:
        try:
            async for event in orchestrator.run():
                await _emit_event(
                    run_id,
                    event.event,
                    event.data,
                    event_id=str(event.timestamp),
                )
        except Exception as exc:
            log.exception("Retry pipeline execution failed for %s", run_id)
            await _emit_event(run_id, "stage_failed", {"error": str(exc)})

    task = asyncio.create_task(_execute_retry())
    _ACTIVE_TASKS[run_id] = task
    return {"status": "retrying", "run_id": run_id, "from_stage": retry_from}


@app.post("/api/runs/{run_id}/resume")
async def resume_run(run_id: str) -> dict[str, str]:
    settings = get_settings()
    run_dir = _run_path(run_id)
    if not run_dir.exists():
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")
    if run_id in _ACTIVE_TASKS and not _ACTIVE_TASKS[run_id].done():
        raise HTTPException(status_code=409, detail="Run is already active.")

    (run_dir / "cancelled.flag").unlink(missing_ok=True)
    state_path = run_dir / "run_state.json"
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        state["cancelled"] = False
        state["status"] = "queued"
        state["failed_reason_code"] = None
        state["failed_reason"] = None
        state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    config_path = run_dir / "run_config.json"
    config: dict[str, Any] = {}
    if config_path.exists():
        config_data = json.loads(config_path.read_text(encoding="utf-8"))
        if isinstance(config_data, dict):
            config = config_data
    max_rounds = config.get("max_rounds", settings.max_optimizer_iterations)
    if not isinstance(max_rounds, int) or isinstance(max_rounds, bool) or not 1 <= max_rounds <= 3:
        raise HTTPException(status_code=422, detail="max_rounds must be between 1 and 3.")
    resume_settings = settings.model_copy(
        update={
            "default_model": config.get("builder_model", settings.default_model),
            "judge_model": config.get("judge_model", settings.judge_model),
            "max_optimizer_iterations": max_rounds,
            "default_token_budget": _configured_budget(config, settings),
        }
    )
    llm = _create_llm_client(settings)
    verify_llm_production_guard(llm)

    orchestrator = Orchestrator(
        run_dir=run_dir,
        llm=llm,
        settings=resume_settings,
        resume=True,
        review_requirements=config.get("review_requirements", False),
    )

    async def _execute_pipeline() -> None:
        try:
            async for event in orchestrator.run():
                await _emit_event(
                    run_id,
                    event.event,
                    event.data,
                    event_id=str(event.timestamp),
                )
        except Exception as exc:
            log.exception("Resumed pipeline execution failed for %s", run_id)
            await _emit_event(run_id, "stage_failed", {"error": str(exc)})

    task = asyncio.create_task(_execute_pipeline())
    _ACTIVE_TASKS[run_id] = task
    return {"status": "resumed", "run_id": run_id}


@app.get("/api/runs/{run_id}/scorecard")
async def get_scorecard(run_id: str) -> dict[str, Any]:
    run_dir = _run_path(run_id)
    path = run_dir / "scorecard.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Scorecard not yet generated for this run")
    scorecard = cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))
    iterations = scorecard.get("iterations", [])
    if iterations:
        final_iteration = iterations[-1]
        n_cases = final_iteration.get("n_cases", 0)
        n_passed = final_iteration.get("n_passed", 0)
        scorecard["final_score"] = n_passed / n_cases if n_cases else 0.0
        scorecard["final_mean_score"] = final_iteration.get("score_mean", 0.0)
    judge_path = run_dir / "judge_report.json"
    if judge_path.exists():
        judge_report = json.loads(judge_path.read_text(encoding="utf-8"))
        eval_path = run_dir / "evalset.json"
        eval_cases = (
            json.loads(eval_path.read_text(encoding="utf-8")).get("cases", [])
            if eval_path.exists()
            else []
        )
        eval_by_id = {case.get("id"): case for case in eval_cases if isinstance(case, dict)}
        type_distribution = {"answerable": 0, "out_of_scope": 0, "edge": 0}
        for case in eval_by_id.values():
            case_type = case.get("case_type")
            if case_type in type_distribution:
                type_distribution[case_type] += 1
        scorecard["eval_set_summary"] = {
            "total_cases": len(eval_cases),
            "type_distribution": type_distribution,
        }
        case_results = []
        optimizer_categories = _optimizer_failure_categories(run_dir)
        for result in judge_report.get("cases", []):
            if not isinstance(result, dict):
                continue
            eval_case = eval_by_id.get(result.get("case_id"), {})
            rubric_meta = result.get("rubric_meta", {})
            case_results.append(
                {
                    **result,
                    "failure_category": optimizer_categories.get(
                        result.get("case_id"), result.get("failure_category", "other")
                    ),
                    "question": eval_case.get("question", result.get("question", "")),
                    "expected_facts": eval_case.get("key_facts", []),
                    "source_doc": eval_case.get("source_doc", ""),
                    "judge_raw_output": (
                        rubric_meta.get("raw_output", {}) if isinstance(rubric_meta, dict) else {}
                    ),
                }
            )
        scorecard["case_results"] = case_results
        scorecard["judge_unavailable_count"] = judge_report.get("summary", {}).get(
            "judge_unavailable_count", 0
        )
    optimizer_path = run_dir / "optimizer_status.json"
    if optimizer_path.exists():
        scorecard["optimizer_status"] = json.loads(optimizer_path.read_text(encoding="utf-8"))
    eval_stats_path = run_dir / "eval_stats.json"
    if eval_stats_path.exists():
        scorecard["eval_stats"] = json.loads(eval_stats_path.read_text(encoding="utf-8"))
    return scorecard


@app.get("/api/runs/{run_id}/changelog")
async def get_changelog(run_id: str) -> list[dict[str, Any]]:
    path = _run_path(run_id) / "optimizer_changelog.json"
    if not path.exists():
        return []
    return cast(list[dict[str, Any]], json.loads(path.read_text(encoding="utf-8")))


@app.get("/api/runs/{run_id}/requirements")
async def get_requirements(run_id: str) -> dict[str, Any]:
    path = _run_path(run_id) / "requirements.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="requirements.json not yet generated")
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


@app.put("/api/runs/{run_id}/requirements")
async def update_requirements(run_id: str, payload: dict[str, Any]) -> dict[str, str]:
    run_dir = _run_path(run_id)
    state_path = run_dir / "run_state.json"
    if not state_path.exists():
        raise HTTPException(status_code=404, detail="Run not found")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    if not state.get("paused_at_checkpoint"):
        raise HTTPException(status_code=409, detail="Requirements can only be edited while paused.")
    try:
        requirements = Requirements.model_validate(payload)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail="Invalid requirements payload.") from exc
    path = run_dir / "requirements.json"
    path.write_text(requirements.model_dump_json(indent=2), encoding="utf-8")
    requirement_lines = [
        f"# Agent Requirements: {requirements.scope}",
        f"- **Audience**: {requirements.audience}",
        f"- **Tone**: {requirements.tone}",
        "",
        "## Must Answer Topics:",
        *[f"- {topic}" for topic in requirements.must_answer_topics],
        "",
        "## Must Refuse Topics:",
        *[f"- {topic}" for topic in requirements.must_refuse_topics],
        "",
        "## Open Risks:",
        *[f"- {risk}" for risk in requirements.open_risks],
    ]
    (run_dir / "requirements.md").write_text("\n".join(requirement_lines), encoding="utf-8")
    await _emit_event(run_id, "requirements_updated", {"run_id": run_id})
    return {"status": "updated", "run_id": run_id}


@app.get("/api/runs/{run_id}/evalset")
async def get_evalset(run_id: str) -> dict[str, Any]:
    path = _run_path(run_id) / "evalset.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="evalset.json not yet generated")
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


@app.get("/api/runs/{run_id}/results")
async def get_results(run_id: str) -> dict[str, Any]:
    run_dir = _run_path(run_id)
    for name in ("results.json", "eval_results.json", "scorecard.json"):
        path = run_dir / name
        if path.exists():
            return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))
    raise HTTPException(status_code=404, detail="Evaluation results not yet generated")


@app.get("/api/runs/{run_id}/trace")
async def get_trace(run_id: str) -> list[dict[str, Any]]:
    path = _run_path(run_id) / "trace.jsonl"
    if not path.exists():
        return []
    traces: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                entry = json.loads(line)
            except json.JSONDecodeError as exc:
                log.warning("Ignoring invalid trace JSON at %s:%d: %s", path, line_number, exc)
                continue
            if isinstance(entry, dict):
                traces.append(entry)
            else:
                log.warning("Ignoring non-object trace entry at %s:%d", path, line_number)
    return traces


@app.get("/api/runs/{run_id}/report")
async def get_report(run_id: str) -> dict[str, str]:
    path = _run_path(run_id) / "report.md"
    if not path.exists():
        raise HTTPException(status_code=404, detail="report.md not yet generated")
    return {"content": path.read_text(encoding="utf-8")}


# ---------------------------------------------------------------------------
# Interactive Chat Endpoints (Server-Side Session Persistence)
# ---------------------------------------------------------------------------


@app.get("/api/runs/{run_id}/chat")
async def list_chat_sessions(run_id: str) -> list[dict[str, Any]]:
    chat_dir = _run_path(run_id) / "chat"
    if not chat_dir.exists():
        return []
    sessions = []
    for p in sorted(chat_dir.glob("*.jsonl"), key=lambda f: f.stat().st_mtime, reverse=True):
        lines = [line for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        last_msg = ""
        if lines:
            try:
                last_entry = json.loads(lines[-1])
            except json.JSONDecodeError as exc:
                log.warning("Invalid final chat message in %s: %s", p, exc)
            else:
                if isinstance(last_entry, dict):
                    last_msg = str(last_entry.get("content", ""))[:100]
        sessions.append(
            {
                "session_id": p.stem,
                "message_count": len(lines),
                "last_message": last_msg,
                "updated_at": p.stat().st_mtime,
            }
        )
    return sessions


@app.get("/api/runs/{run_id}/chat/{session_id}")
async def get_chat_session(run_id: str, session_id: str) -> dict[str, Any]:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", session_id):
        raise HTTPException(status_code=400, detail="Invalid chat session ID.")
    session_file = _run_path(run_id) / "chat" / f"{session_id}.jsonl"
    if not session_file.exists():
        return {"session_id": session_id, "messages": []}
    messages: list[dict[str, Any]] = []
    for line_number, line in enumerate(session_file.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                message = json.loads(line)
            except json.JSONDecodeError as exc:
                log.error("Invalid chat message in %s:%d: %s", session_file, line_number, exc)
                raise HTTPException(
                    status_code=500, detail="Chat history could not be read."
                ) from exc
            if not isinstance(message, dict):
                log.error("Non-object chat message in %s:%d", session_file, line_number)
                raise HTTPException(status_code=500, detail="Chat history could not be read.")
            messages.append(message)
    return {"session_id": session_id, "messages": messages}


@app.post("/api/runs/{run_id}/chat")
async def chat_with_agent(
    run_id: str,
    payload: ChatRequest,
) -> EventSourceResponse:
    settings = get_settings()
    run_dir = _run_path(run_id)
    if not run_dir.exists():
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")

    agent_path = run_dir / "agent_final.json"
    if not agent_path.exists():
        v_agents = sorted(run_dir.glob("agent_v*.json"))
        if v_agents:
            agent_path = v_agents[-1]
        else:
            raise HTTPException(
                status_code=404, detail=f"No compiled agent definition found in {run_id}"
            )

    message = payload.message.strip()
    session_id = payload.session_id
    if not isinstance(session_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", session_id):
        raise HTTPException(status_code=400, detail="Invalid chat session ID.")
    if not message:
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    chat_dir = run_dir / "chat"
    chat_dir.mkdir(parents=True, exist_ok=True)
    session_file = chat_dir / f"{session_id}.jsonl"

    user_record = {
        "id": str(uuid.uuid4())[:8],
        "role": "user",
        "content": message,
        "timestamp": time.time(),
    }
    # Load or initialize chat runner with HybridRetriever
    runner_key = f"{run_id}:{session_id}"
    if runner_key not in _CHAT_RUNNERS:
        agent_def = AgentDefinition(**json.loads(agent_path.read_text(encoding="utf-8")))
        retriever = HybridRetriever.load(run_dir)
        llm = _create_llm_client(settings)
        verify_llm_production_guard(llm)
        run_config_path = run_dir / "run_config.json"
        run_config = (
            json.loads(run_config_path.read_text(encoding="utf-8"))
            if run_config_path.exists()
            else {}
        )
        chat_model = run_config.get("builder_model", settings.default_model)
        chat_model = run_config.get("chat_model", chat_model)
        runner = ChatRunner(
            definition=agent_def,
            retriever=retriever,
            client=llm,
            model=chat_model,
            role_config=settings.role_config("chat"),
            trace_dir=run_dir,
        )
        if session_file.exists():
            saved_records: list[dict[str, Any]] = []
            for line in session_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    saved_record = json.loads(line)
                except json.JSONDecodeError:
                    log.warning("Skipping malformed chat history line for %s", session_id)
                    continue
                if (
                    isinstance(saved_record, dict)
                    and saved_record.get("role") in {"user", "assistant"}
                    and isinstance(saved_record.get("content"), str)
                ):
                    saved_records.append(saved_record)
            if (
                saved_records
                and saved_records[-1].get("role") == "user"
                and saved_records[-1].get("content") == message
            ):
                saved_records.pop()
            runner.history = [
                Message(
                    role="assistant" if record["role"] == "assistant" else "user",
                    content=record["content"],
                )
                for record in saved_records
            ]
        _CHAT_RUNNERS[runner_key] = runner

    runner = _CHAT_RUNNERS[runner_key]
    with session_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(user_record) + "\n")

    async def chat_generator() -> AsyncIterator[dict[str, str]]:
        try:
            chat_resp = await runner.chat(message)
            contract = chat_resp.contract
            answer = contract.answer
            raw_citations = contract.citations
            citations = [c.model_dump() if hasattr(c, "model_dump") else c for c in raw_citations]
            tool_calls = contract.tool_calls_made
            refused = contract.refusal_flag

            # Stream words with slight delay for responsive UX
            words = answer.split(" ")
            for i, word in enumerate(words):
                token = word if i == 0 else " " + word
                yield {"event": "token", "data": json.dumps({"token": token})}
                await asyncio.sleep(0.015)

            # Save assistant record to session file
            assistant_record = {
                "id": str(uuid.uuid4())[:8],
                "role": "assistant",
                "content": answer,
                "citations": citations,
                "tool_calls": tool_calls,
                "refused": refused,
                "timestamp": time.time(),
            }
            with session_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(assistant_record) + "\n")

            # Final payload
            yield {
                "event": "done",
                "data": json.dumps(
                    {
                        "answer": answer,
                        "citations": citations,
                        "tool_calls": tool_calls,
                        "refused": refused,
                        "session_id": session_id,
                    }
                ),
            }
        except Exception:
            log.exception("Chat execution error")
            yield {
                "event": "error",
                "data": json.dumps({"error": "The agent could not respond. Please retry."}),
            }

    return EventSourceResponse(chat_generator())


@app.delete("/api/runs/{run_id}/chat/{session_id}")
async def reset_chat_session(run_id: str, session_id: str) -> dict[str, str]:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", session_id):
        raise HTTPException(status_code=400, detail="Invalid chat session ID.")
    session_file = _run_path(run_id) / "chat" / f"{session_id}.jsonl"
    if session_file.exists():
        try:
            session_file.unlink()
        except Exception as e:
            log.warning("Could not delete session file: %s", e)
    runner_key = f"{run_id}:{session_id}"
    if runner_key in _CHAT_RUNNERS:
        _CHAT_RUNNERS[runner_key].reset()
    return {"status": "deleted", "session_id": session_id}
