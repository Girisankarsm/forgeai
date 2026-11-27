"""
M8 — State-machine orchestrator.

Coordinates the full ForgeAI pipeline:
  intake → groundability → generator → eval_generator → optimizer_loop

Each stage transitions the RunState and emits SSE-compatible events.
Supports resume: re-reads existing JSON artefacts to skip completed stages.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import AsyncIterator

from forgeai.core.models import (
    AgentDefinition,
    RunState,
    StageStatus,
    StageState,
)
from forgeai.llm.base import LLMClient
from forgeai.settings import Settings

log = logging.getLogger(__name__)


class PipelineEvent:
    """SSE event emitted by the orchestrator."""

    def __init__(self, event: str, data: dict):
        self.event = event
        self.data = data

    def to_sse(self) -> str:
        payload = json.dumps(self.data)
        return f"event: {self.event}\ndata: {payload}\n\n"


class Orchestrator:
    """
    Runs the ForgeAI build pipeline as an async generator of PipelineEvent.

    Usage::

        async for event in Orchestrator(run_dir, llm, settings).run():
            await sse_queue.put(event.to_sse())
    """

    STAGE_ORDER = [
        "intake",
        "groundability",
        "generator",
        "eval_generator",
        "optimizer",
    ]

    def __init__(
        self,
        run_dir: Path,
        llm: LLMClient,
        settings: Settings,
        *,
        resume: bool = True,
    ) -> None:
        self.run_dir = run_dir
        self.llm = llm
        self.settings = settings
        self.resume = resume
        self._state_path = run_dir / "run_state.json"

    # ------------------------------------------------------------------
    # State helpers
    # ------------------------------------------------------------------

    def _load_state(self) -> RunState:
        if self.resume and self._state_path.exists():
            data = json.loads(self._state_path.read_text())
            return RunState(**data)
        run_id = self.run_dir.name
        return RunState(
            run_id=run_id,
            stages=[StageState(name=s) for s in self.STAGE_ORDER],
        )

    def _save_state(self, state: RunState) -> None:
        self._state_path.write_text(state.model_dump_json(indent=2))

    def _stage_state(self, state: RunState, name: str) -> StageState:
        for s in state.stages:
            if s.name == name:
                return s
        ss = StageState(name=name)
        state.stages.append(ss)
        return ss

    # ------------------------------------------------------------------
    # Pipeline
    # ------------------------------------------------------------------

    async def run(self) -> AsyncIterator[PipelineEvent]:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        state = self._load_state()

        yield PipelineEvent("run_started", {"run_id": state.run_id})

        for stage_name in self.STAGE_ORDER:
            ss = self._stage_state(state, stage_name)

            # Resume: skip already-done stages
            if ss.status == StageStatus.DONE:
                log.info("Skipping completed stage: %s", stage_name)
                yield PipelineEvent("stage_skipped", {"stage": stage_name})
                continue

            # Mark running
            ss.status = StageStatus.RUNNING
            self._save_state(state)
            yield PipelineEvent("stage_started", {"stage": stage_name})

            try:
                async for event in self._run_stage(stage_name, state):
                    yield event

                ss.status = StageStatus.DONE
                self._save_state(state)
                yield PipelineEvent("stage_done", {"stage": stage_name})

            except Exception as exc:
                ss.status = StageStatus.FAILED
                ss.error = str(exc)
                state.blocked = True
                self._save_state(state)
                log.exception("Stage %s failed: %s", stage_name, exc)
                yield PipelineEvent(
                    "stage_failed", {"stage": stage_name, "error": str(exc)}
                )
                break

        yield PipelineEvent(
            "run_finished",
            {
                "run_id": state.run_id,
                "blocked": state.blocked,
                "warn": state.warn,
            },
        )

    async def _run_stage(
        self, stage_name: str, state: RunState
    ) -> AsyncIterator[PipelineEvent]:
        """Dispatch to the appropriate stage runner."""
        if stage_name == "intake":
            yield PipelineEvent("log", {"msg": "Running intake stage…"})
            yield PipelineEvent("meter", {"stage": "intake", "value": 0.5})
            # Real implementation: await intake_stage.run(...)
            yield PipelineEvent("meter", {"stage": "intake", "value": 1.0})

        elif stage_name == "groundability":
            yield PipelineEvent("log", {"msg": "Running groundability guard…"})
            yield PipelineEvent("meter", {"stage": "groundability", "value": 1.0})

        elif stage_name == "generator":
            yield PipelineEvent("log", {"msg": "Generating agent definition…"})
            yield PipelineEvent("meter", {"stage": "generator", "value": 1.0})

        elif stage_name == "eval_generator":
            yield PipelineEvent("log", {"msg": "Generating eval cases…"})
            yield PipelineEvent("meter", {"stage": "eval_generator", "value": 1.0})

        elif stage_name == "optimizer":
            yield PipelineEvent("log", {"msg": "Running critic-optimizer loop…"})
            yield PipelineEvent("meter", {"stage": "optimizer", "value": 1.0})

        else:
            raise ValueError(f"Unknown stage: {stage_name}")
