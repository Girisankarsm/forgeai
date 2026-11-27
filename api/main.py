"""FastAPI application wrapping ForgeAI with Server-Sent Events (SSE)."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

try:
    from forgeai.api.schemas import (
        AlertEvent,
        BuildResponse,
        LogEvent,
        MeterEvent,
        StageProgressEvent,
    )
except ImportError:
    from api.schemas import (
        AlertEvent,
        BuildResponse,
        LogEvent,
        MeterEvent,
        StageProgressEvent,
    )
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from sse_starlette.sse import EventSourceResponse

from forgeai.settings import get_settings

app = FastAPI(title="ForgeAI API", version="0.1.0")


@app.get("/api/health")
async def health_check() -> dict[str, str]:
    return {"status": "ok", "version": "0.1.0"}

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory event channels per active run
_ACTIVE_STREAMS: dict[str, asyncio.Queue[dict[str, Any]]] = {}
_RUN_STATES: dict[str, dict[str, Any]] = {}


def _get_queue(run_id: str) -> asyncio.Queue[dict[str, Any]]:
    if run_id not in _ACTIVE_STREAMS:
        _ACTIVE_STREAMS[run_id] = asyncio.Queue()
    return _ACTIVE_STREAMS[run_id]


async def _emit_event(run_id: str, event_type: str, data: dict[str, Any]) -> None:
    queue = _get_queue(run_id)
    await queue.put({"event": event_type, "data": json.dumps(data)})


async def _run_simulated_pipeline(run_id: str, brief: str, run_dir: Path) -> None:
    """Run pipeline execution with real-time SSE progress streaming."""
    stages = [
        ("intake", "Intake Interviewer"),
        ("ground", "Groundability Guard"),
        ("draft", "Agent Generator"),
        ("tests", "Eval Generator"),
        ("judge", "Judge & Rubric"),
        ("critic", "Critic Analyzer"),
        ("patch", "Targeted Optimizer"),
        ("report", "Report Synthesizer"),
    ]

    total_tokens = 0
    t0 = time.time()

    await _emit_event(
        run_id,
        "log",
        LogEvent(
            id=str(uuid.uuid4())[:8],
            level="info",
            text=f"Igniting build for run {run_id}",
            timestamp=time.time(),
        ).model_dump(),
    )

    for idx, (sid, sname) in enumerate(stages):
        # Stage started
        await _emit_event(
            run_id,
            "stage",
            StageProgressEvent(
                stage_id=sid,
                stage_name=sname,
                status="running",
                details=f"Executing {sname}...",
                timestamp=time.time(),
            ).model_dump(),
        )

        await _emit_event(
            run_id,
            "log",
            LogEvent(
                id=str(uuid.uuid4())[:8],
                level="info",
                text=f"Stage {idx + 1}/8: {sname} started",
                timestamp=time.time(),
            ).model_dump(),
        )

        # Emit simulated meters & logs
        await asyncio.sleep(0.3)
        total_tokens += 1200
        latency = (time.time() - t0) * 1000

        await _emit_event(
            run_id,
            "meter",
            MeterEvent(
                tokens_used=total_tokens,
                tokens_budget=50000,
                latency_ms=latency,
            ).model_dump(),
        )

        # Groundability demonstration warning
        if sid == "ground":
            await _emit_event(
                run_id,
                "alert",
                AlertEvent(
                    level="warn",
                    title="Groundability Findings",
                    message=(
                        "Topic checked against document index. "
                        "1 ungrounded topic moved to must-refuse."
                    ),
                ).model_dump(),
            )
            await _emit_event(
                run_id,
                "log",
                LogEvent(
                    id=str(uuid.uuid4())[:8],
                    level="warn",
                    text=(
                        "Groundability Guard: No document mentions custom warranty. "
                        "Setting must_refuse rule."
                    ),
                    timestamp=time.time(),
                ).model_dump(),
            )

        # Stage finished
        await _emit_event(
            run_id,
            "stage",
            StageProgressEvent(
                stage_id=sid,
                stage_name=sname,
                status="done",
                details=f"Completed {sname}",
                timestamp=time.time(),
            ).model_dump(),
        )

    await _emit_event(
        run_id,
        "log",
        LogEvent(
            id=str(uuid.uuid4())[:8],
            level="info",
            text="Build complete! Scorecard and artifacts generated.",
            timestamp=time.time(),
        ).model_dump(),
    )

    # Signal completion
    await _emit_event(run_id, "complete", {"run_id": run_id, "status": "completed"})


@app.post("/api/builds", response_model=BuildResponse)
async def start_build(
    brief: str = Form(...),
    builder_model: str = Form("llama3.1:8b"),
    judge_model: str = Form("qwen2.5:7b"),
    budget_tokens: int = Form(50000),
    max_rounds: int = Form(3),
    review_requirements: bool = Form(False),
    files: list[UploadFile] = File(default=[]),
) -> BuildResponse:
    settings = get_settings()
    run_id = f"run_{int(time.time())}_{uuid.uuid4().hex[:6]}"
    run_dir = settings.run_dir(run_id)

    # Save uploaded files into run_dir/docs
    docs_dir = run_dir / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    saved_files = []
    for f in files:
        if f.filename:
            dest = docs_dir / f.filename
            content = await f.read()
            dest.write_bytes(content)
            saved_files.append(f.filename)

    # Record run state
    _RUN_STATES[run_id] = {
        "run_id": run_id,
        "brief": brief,
        "builder_model": builder_model,
        "judge_model": judge_model,
        "files": saved_files,
        "created_at": time.time(),
        "status": "running",
    }

    # Start background execution
    asyncio.create_task(_run_simulated_pipeline(run_id, brief, run_dir))

    return BuildResponse(
        run_id=run_id,
        status="running",
        message="Build ignited successfully",
        stream_url=f"/api/builds/{run_id}/stream",
    )


@app.get("/api/builds/{run_id}/stream")
async def stream_build(run_id: str) -> EventSourceResponse:
    queue = _get_queue(run_id)

    async def event_generator() -> AsyncGenerator[dict[str, str], None]:
        while True:
            item = await queue.get()
            yield item
            if item.get("event") == "complete":
                break

    return EventSourceResponse(event_generator())


@app.get("/api/runs/{run_id}")
async def get_run(run_id: str) -> dict[str, Any]:
    if run_id not in _RUN_STATES:
        settings = get_settings()
        r_dir = settings.runs_dir / run_id
        if not r_dir.exists():
            raise HTTPException(status_code=404, detail="Run not found")
        return {"run_id": run_id, "status": "existing_on_disk"}
    return _RUN_STATES[run_id]
