"""
Production-grade FastAPI application for ForgeAI.
All data is read from and written to runs/<run_id>/ on disk.
Zero mock data, zero canned loops.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from sse_starlette.sse import EventSourceResponse

from forgeai.core.models import (
    AgentDefinition,
    Requirements,
    RunState,
    Scorecard,
    StageStatus,
)
from forgeai.llm.guard import verify_llm_production_guard
from forgeai.llm.ollama import OllamaClient
from forgeai.orchestrator.orchestrator import Orchestrator
from forgeai.runner.chat_runner import ChatRunner
from forgeai.settings import get_settings

log = logging.getLogger(__name__)

app = FastAPI(title="ForgeAI API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_ACTIVE_STREAMS: dict[str, asyncio.Queue[dict[str, Any]]] = {}
_ACTIVE_TASKS: dict[str, asyncio.Task[None]] = {}
_CHAT_RUNNERS: dict[str, ChatRunner] = {}
_CHAT_SESSIONS: dict[str, list[dict[str, Any]]] = {}


def _get_queue(run_id: str) -> asyncio.Queue[dict[str, Any]]:
    if run_id not in _ACTIVE_STREAMS:
        _ACTIVE_STREAMS[run_id] = asyncio.Queue()
    return _ACTIVE_STREAMS[run_id]


async def _emit_event(run_id: str, event_type: str, data: dict[str, Any]) -> None:
    queue = _get_queue(run_id)
    await queue.put({"event": event_type, "data": json.dumps(data)})


@app.get("/api/health")
async def health_check() -> dict[str, str]:
    return {"status": "ok", "version": "1.0.0"}


# ---------------------------------------------------------------------------
# Runs CRUD & Filesystem endpoints
# ---------------------------------------------------------------------------

@app.get("/runs")
@app.get("/api/runs")
async def list_runs() -> list[dict[str, Any]]:
    """List all real runs found in the runs/ folder."""
    settings = get_settings()
    runs_dir = settings.runs_dir
    if not runs_dir.exists():
        return []

    results = []
    for d in sorted(runs_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not d.is_dir() or not d.name.startswith("run_"):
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
                score = sc.get("final_score", 0.0)
            except Exception:
                pass

        status = "pending"
        builder_model = settings.default_model
        judge_model = settings.judge_model
        brief = ""

        if state_path.exists():
            try:
                st = json.loads(state_path.read_text(encoding="utf-8"))
                if st.get("blocked"):
                    status = "blocked"
                elif all(s.get("status") == "done" for s in st.get("stages", [])):
                    status = "completed"
                elif any(s.get("status") == "failed" for s in st.get("stages", [])):
                    status = "failed"
                elif any(s.get("status") == "running" for s in st.get("stages", [])):
                    status = "running"
            except Exception:
                pass

        req_path = d / "requirements.json"
        if req_path.exists():
            try:
                req = json.loads(req_path.read_text(encoding="utf-8"))
                brief = req.get("scope", "")
            except Exception:
                pass

        results.append({
            "id": d.name,
            "brief": brief or f"ForgeAI Run {d.name}",
            "date": time.strftime("%Y-%m-%d %H:%M", time.localtime(d.stat().st_mtime)),
            "builderModel": builder_model,
            "judgeModel": judge_model,
            "score": round(score, 4),
            "status": status,
            "hasAgent": agent_path.exists(),
        })

    return results


@app.post("/runs")
@app.post("/api/builds")
@app.post("/api/runs")
async def create_run(
    brief: str = Form(...),
    builder_model: str = Form("llama3.1:8b"),
    judge_model: str = Form("qwen2.5:7b"),
    budget_tokens: int = Form(50000),
    max_rounds: int = Form(3),
    review_requirements: bool = Form(False),
    files: list[UploadFile] = File(default=[]),
) -> dict[str, Any]:
    """Create a new run folder on disk and kick off real background execution."""
    settings = get_settings()
    run_id = f"run_{int(time.time())}_{uuid.uuid4().hex[:6]}"
    run_dir = settings.run_dir(run_id)
    docs_dir = run_dir / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)

    # Save uploaded files to disk
    for f in files:
        if f.filename:
            dest = docs_dir / f.filename
            with dest.open("wb") as buffer:
                shutil.copyfileobj(f.file, buffer)

    # Save initial brief.txt
    (run_dir / "brief.txt").write_text(brief, encoding="utf-8")

    # Initialize LLM Client with guard
    llm = OllamaClient(
        base_url=settings.ollama_base_url,
        timeout=settings.request_timeout,
    )
    verify_llm_production_guard(llm)

    # Launch background orchestrator task
    orchestrator = Orchestrator(
        run_dir=run_dir,
        llm=llm,
        settings=settings,
        resume=True,
    )

    async def _execute_pipeline():
        try:
            async for event in orchestrator.run():
                await _emit_event(run_id, event.event, event.data)
                # Append to trace.jsonl
                trace_entry = {
                    "timestamp": time.time(),
                    "event": event.event,
                    "data": event.data,
                }
                with (run_dir / "trace.jsonl").open("a", encoding="utf-8") as tf:
                    tf.write(json.dumps(trace_entry) + "\n")
        except Exception as exc:
            log.exception("Pipeline execution failed for %s", run_id)
            await _emit_event(run_id, "stage_failed", {"error": str(exc)})

    task = asyncio.create_task(_execute_pipeline())
    _ACTIVE_TASKS[run_id] = task

    return {
        "run_id": run_id,
        "status": "running",
        "message": f"Run {run_id} initiated successfully",
    }


# ---------------------------------------------------------------------------
# SSE Event Stream
# ---------------------------------------------------------------------------

@app.get("/runs/{run_id}/events")
@app.get("/api/builds/{run_id}/stream")
@app.get("/api/runs/{run_id}/events")
async def stream_events(run_id: str) -> EventSourceResponse:
    queue = _get_queue(run_id)

    async def event_generator():
        while True:
            item = await queue.get()
            yield item
            if item.get("event") in ("run_finished", "complete"):
                break

    return EventSourceResponse(event_generator())


# ---------------------------------------------------------------------------
# Run Artifact Getters
# ---------------------------------------------------------------------------

@app.get("/runs/{run_id}")
@app.get("/api/runs/{run_id}")
async def get_run(run_id: str) -> dict[str, Any]:
    settings = get_settings()
    run_dir = settings.runs_dir / run_id
    if not run_dir.exists():
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found on disk")

    state_path = run_dir / "run_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    
    docs_dir = run_dir / "docs"
    files = [f.name for f in docs_dir.iterdir() if f.is_file()] if docs_dir.exists() else []

    return {"run_id": run_id, "state": state, "files": files, "status": "running"}


@app.get("/runs/{run_id}/scorecard")
@app.get("/api/runs/{run_id}/scorecard")
async def get_scorecard(run_id: str) -> dict[str, Any]:
    settings = get_settings()
    path = settings.runs_dir / run_id / "scorecard.json"
    if not path.exists():
        # Fallback to judge_report.json if present
        jpath = settings.runs_dir / run_id / "judge_report.json"
        if jpath.exists():
            return json.loads(jpath.read_text(encoding="utf-8"))
        raise HTTPException(status_code=404, detail="Scorecard not yet generated for this run")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/runs/{run_id}/changelog")
@app.get("/api/runs/{run_id}/changelog")
async def get_changelog(run_id: str) -> list[dict[str, Any]]:
    settings = get_settings()
    path = settings.runs_dir / run_id / "optimizer_changelog.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/runs/{run_id}/report")
@app.get("/api/runs/{run_id}/report")
async def get_report(run_id: str) -> dict[str, str]:
    settings = get_settings()
    path = settings.runs_dir / run_id / "report.md"
    if not path.exists():
        raise HTTPException(status_code=404, detail="report.md not yet generated")
    return {"content": path.read_text(encoding="utf-8")}


# ---------------------------------------------------------------------------
# Interactive Chat Endpoint
# ---------------------------------------------------------------------------

@app.post("/runs/{run_id}/chat")
@app.post("/api/runs/{run_id}/chat")
async def chat_with_agent(
    run_id: str,
    payload: dict[str, Any],
) -> EventSourceResponse:
    settings = get_settings()
    run_dir = settings.runs_dir / run_id
    if not run_dir.exists():
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")

    agent_path = run_dir / "agent_final.json"
    if not agent_path.exists():
        v_agents = sorted(run_dir.glob("agent_v*.json"))
        if v_agents:
            agent_path = v_agents[-1]
        else:
            raise HTTPException(status_code=404, detail=f"No compiled agent definition found in {run_id}")

    message = payload.get("message", "").strip()
    session_id = payload.get("session_id", "default")
    if not message:
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    # Load or initialize chat runner
    if run_id not in _CHAT_RUNNERS:
        agent_def = AgentDefinition(**json.loads(agent_path.read_text(encoding="utf-8")))
        llm = OllamaClient(
            base_url=settings.ollama_base_url,
            timeout=settings.request_timeout,
        )
        verify_llm_production_guard(llm)
        _CHAT_RUNNERS[run_id] = ChatRunner(
            agent=agent_def,
            llm=llm,
            docs_dir=run_dir / "docs",
        )

    runner = _CHAT_RUNNERS[run_id]

    async def chat_generator():
        try:
            # Yield token stream followed by completion event
            answer, citations, tool_calls, refused = await runner.answer(message)
            
            # Send tokens in chunks for natural stream
            words = answer.split(" ")
            for i, word in enumerate(words):
                token = word if i == 0 else " " + word
                yield {"event": "token", "data": json.dumps({"token": token})}
                await asyncio.sleep(0.02)

            # Emit final structured payload
            yield {
                "event": "done",
                "data": json.dumps({
                    "answer": answer,
                    "citations": citations,
                    "tool_calls": tool_calls,
                    "refused": refused,
                }),
            }
        except Exception as exc:
            log.exception("Chat execution error")
            yield {
                "event": "error",
                "data": json.dumps({"error": str(exc)}),
            }

    return EventSourceResponse(chat_generator())


@app.delete("/runs/{run_id}/chat/{session_id}")
@app.delete("/api/runs/{run_id}/chat/{session_id}")
async def reset_chat_session(run_id: str, session_id: str) -> dict[str, str]:
    if session_id in _CHAT_SESSIONS:
        del _CHAT_SESSIONS[session_id]
    return {"status": "reset", "session_id": session_id}
