"""
M8 — State-machine orchestrator.

Coordinates the full ForgeAI pipeline:
  intake → groundability → generator → eval_generator → optimizer

Each stage transitions the RunState and emits SSE-compatible events.
Supports resume: re-reads existing JSON artefacts to skip completed stages
when stage input hashes match; invalidates cached stages on changed inputs.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from forgeai.core.models import (
    AgentDefinition,
    CoverageStatus,
    GroundabilitySummary,
    Requirements,
    RunState,
    Scorecard,
    StageState,
    StageStatus,
)
from forgeai.core.pipeline import PIPELINE_STAGES
from forgeai.core.profiles import EvaluationProfile, get_profile, select_profile_cases
from forgeai.ingest.chunking import chunk_documents
from forgeai.ingest.loaders import load_directory
from forgeai.judge.types import JudgeCaseInput, JudgeCitation
from forgeai.llm.base import LLMClient
from forgeai.llm.budget import BudgetedLLMClient, BudgetExhausted
from forgeai.optimizer.loop import run_optimizer
from forgeai.orchestrator.reporter import generate_markdown_report
from forgeai.retrieval.hybrid import HybridRetriever
from forgeai.runner.chat_runner import ChatRunner
from forgeai.settings import LLMRole, Settings
from forgeai.stages.eval_generator import EvalGeneratorInput, EvalGeneratorStage
from forgeai.stages.generator import AgentGeneratorStage, GeneratorInput
from forgeai.stages.groundability import GroundabilityGuardStage, GroundabilityInput
from forgeai.stages.intake import (
    IntakeInput,
    IntakeInterviewerStage,
    IntakeQuestion,
)

log = logging.getLogger(__name__)


def mark_budget_exhausted(
    run_dir: Path,
    state: RunState,
    stage_name: str,
    budget_client: BudgetedLLMClient,
    settings: Settings,
) -> None:
    """Persist a graceful budget stop and report the stage that could not continue."""
    for stage in PIPELINE_STAGES:
        if not any(item.name == stage.name for item in state.stages):
            state.stages.append(StageState(name=stage.name))

    stopped_index = next(
        (index for index, stage in enumerate(PIPELINE_STAGES) if stage.name == stage_name),
        len(PIPELINE_STAGES),
    )
    reason = (
        f"Token budget exhausted during stage '{stage_name}' "
        f"({budget_client.tokens_used} / {budget_client.budget_tokens} tokens)."
    )
    for index, stage in enumerate(PIPELINE_STAGES):
        stage_state = next(item for item in state.stages if item.name == stage.name)
        if index == stopped_index:
            stage_state.status = StageStatus.DEGRADED
            stage_state.degradation_reason = reason
        elif index > stopped_index and stage_state.status in (
            StageStatus.PENDING,
            StageStatus.RUNNING,
        ):
            stage_state.status = StageStatus.SKIPPED

    state.budget_tokens = budget_client.budget_tokens
    state.budget_exhausted = True
    state.budget_exhausted_stage = stage_name
    state.completion_reason = "budget_exhausted"
    state.total_prompt_tokens = budget_client.prompt_tokens
    state.total_completion_tokens = budget_client.completion_tokens
    state.warn = True
    state.blocked = False
    state.cancelled = False
    state.interrupted = False
    state.paused_at_checkpoint = False
    state.failed_stage = None
    state.failed_reason_code = None
    state.failed_reason = None
    state.status = "completed_with_warnings"
    (run_dir / "run_state.json").write_text(state.model_dump_json(indent=2), encoding="utf-8")

    agent_name = "Incomplete run"
    for filename in ("agent_final.json", "agent_v0.json"):
        agent_path = run_dir / filename
        if not agent_path.is_file():
            continue
        try:
            agent_data = json.loads(agent_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            log.warning("Could not read agent name while reporting budget stop: %s", agent_path)
            break
        if isinstance(agent_data, dict) and isinstance(agent_data.get("name"), str):
            agent_name = agent_data["name"]
            break

    scorecard = None
    scorecard_path = run_dir / "scorecard.json"
    if scorecard_path.is_file():
        try:
            scorecard = Scorecard.model_validate_json(scorecard_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            log.warning("Could not read scorecard while reporting budget stop.")
    judge_data = None
    for filename in ("judge_report.json", "iter_0/judge_report.json"):
        judge_path = run_dir / filename
        if not judge_path.is_file():
            continue
        try:
            judge_data = json.loads(judge_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            log.warning("Could not read judge report while reporting budget stop.")
        break
    changelog_data = None
    changelog_path = run_dir / "optimizer_changelog.json"
    if changelog_path.is_file():
        try:
            parsed_changelog = json.loads(changelog_path.read_text(encoding="utf-8"))
            if isinstance(parsed_changelog, list):
                changelog_data = parsed_changelog
        except (OSError, json.JSONDecodeError):
            log.warning("Could not read optimizer changelog while reporting budget stop.")

    generate_markdown_report(
        run_dir=run_dir,
        agent_name=agent_name,
        scorecard=scorecard,
        judge_data=judge_data,
        changelog_data=changelog_data,
        builder_model=settings.role_config("builder").model,
        judge_model=settings.role_config("judge").model,
        budget_exhaustion={
            "stage": stage_name,
            "tokens_used": budget_client.tokens_used,
            "budget_tokens": budget_client.budget_tokens,
        },
    )


def _prompt_intake_questions(questions: list[IntakeQuestion]) -> dict[str, str]:
    answers: dict[str, str] = {}
    use_defaults = False
    for question in questions[:5]:
        print(f"\n{question.question}")
        if question.why:
            print(f"Why: {question.why}")
        print(f"Default: {question.default or '(no default)'}")
        if use_defaults:
            answers[question.id] = question.default
            continue
        try:
            answer = input("Your answer (press Enter for default): ").strip()
        except (EOFError, KeyboardInterrupt):
            use_defaults = True
            answers[question.id] = question.default
            continue
        answers[question.id] = answer or question.default
    return answers


class PipelineEvent:
    """SSE event emitted by the orchestrator."""

    def __init__(self, event: str, data: dict[str, Any]):
        self.event = event
        self.data = data
        self.timestamp = time.time()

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

    STAGE_ORDER = [stage.name for stage in PIPELINE_STAGES]

    def __init__(
        self,
        run_dir: Path,
        llm: LLMClient,
        settings: Settings,
        *,
        resume: bool = True,
        review_requirements: bool = False,
        profile: EvaluationProfile | None = None,
        auto_intake: bool = True,
    ) -> None:
        self.run_dir = run_dir
        self.llm = BudgetedLLMClient(
            llm,
            budget_tokens=settings.default_token_budget,
            run_dir=run_dir,
        )
        self.settings = settings
        self.resume = resume
        self.review_requirements = review_requirements
        self.profile = profile or get_profile("final")
        self.auto_intake = auto_intake
        self._state_path = run_dir / "run_state.json"

    # ------------------------------------------------------------------
    # Input Hash & State helpers
    # ------------------------------------------------------------------

    def _compute_input_hash(self, stage_name: str) -> str:
        """Compute SHA256 of stage inputs (brief, files in docs/, settings)."""
        hasher = hashlib.sha256()
        brief_file = self.run_dir / "brief.txt"
        if brief_file.exists():
            hasher.update(brief_file.read_bytes())

        docs_dir = self.run_dir / "docs"
        if docs_dir.exists():
            for f in sorted(docs_dir.glob("*")):
                if f.is_file():
                    hasher.update(f.name.encode())
                    hasher.update(f.read_bytes())

        hasher.update(stage_name.encode())
        stage_roles: dict[str, tuple[LLMRole, ...]] = {
            "intake": ("builder",),
            "groundability": ("builder", "embed"),
            "generator": ("builder",),
            "eval_generator": ("builder", "embed"),
            "optimizer": ("chat", "judge"),
        }
        for role in stage_roles[stage_name]:
            role_config = self.settings.role_config(role)
            hasher.update(role.encode())
            hasher.update(role_config.model.encode())
            hasher.update(str(role_config.temperature).encode())
        hasher.update(str(self.review_requirements).encode())
        if stage_name == "intake":
            hasher.update(str(self.auto_intake).encode())
        return hasher.hexdigest()

    def _load_state(self) -> RunState:
        if self.resume and self._state_path.exists():
            try:
                data = json.loads(self._state_path.read_text())
                if data.get("status") == "pending":
                    data["status"] = "queued"
                state = RunState(**data)
                # Mid-run crash / restart recovery:
                has_interrupted = False
                for s in state.stages:
                    if s.status == StageStatus.RUNNING:
                        s.status = StageStatus.PENDING
                        has_interrupted = True
                if has_interrupted:
                    state.interrupted = True
                return state
            except Exception:
                pass

        run_id = self.run_dir.name
        return RunState(
            run_id=run_id,
            stages=[StageState(name=s) for s in self.STAGE_ORDER],
        )

    def _save_state(self, state: RunState) -> None:
        if state.cancelled:
            state.status = "cancelled"
        elif state.blocked or any(s.status == StageStatus.FAILED for s in state.stages):
            state.status = "failed"
            for s in state.stages:
                if s.status == StageStatus.FAILED:
                    state.failed_stage = s.name
                    state.failed_reason = s.error or "Stage failed"
                    state.failed_reason_code = s.error_code or "stage_failed"
                    break
        elif state.stages and all(
            s.status in (StageStatus.DONE, StageStatus.DEGRADED, StageStatus.SKIPPED)
            for s in state.stages
        ):
            state.warn = state.warn or any(s.status == StageStatus.DEGRADED for s in state.stages)
            state.status = "completed_with_warnings" if state.warn else "completed"
        elif state.paused_at_checkpoint:
            state.status = "paused"
        elif state.interrupted:
            state.status = "interrupted"
        elif any(s.status == StageStatus.RUNNING for s in state.stages):
            state.status = "running"
        else:
            state.status = "queued"
        self._state_path.write_text(state.model_dump_json(indent=2))

    def _stage_state(self, state: RunState, name: str) -> StageState:
        for s in state.stages:
            if s.name == name:
                return s
        ss = StageState(name=name)
        state.stages.append(ss)
        return ss

    def _append_trace(
        self, event_type: str, data: dict[str, Any], *, timestamp: float | None = None
    ) -> None:
        trace_file = self.run_dir / "trace.jsonl"
        event_timestamp = timestamp if timestamp is not None else time.time()
        stage_name = data.get("stage")
        role_by_stage = {
            "optimizer": "optimizer",
            "judge": "judge",
            "chat": "chat",
        }
        role = (
            role_by_stage.get(stage_name, "builder") if isinstance(stage_name, str) else "builder"
        )
        entry = {
            "id": str(event_timestamp),
            "timestamp": event_timestamp,
            "event": event_type,
            "role": role,
            "data": data,
        }
        with trace_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    # ------------------------------------------------------------------
    # Pipeline Execution
    # ------------------------------------------------------------------

    async def run(self) -> AsyncIterator[PipelineEvent]:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        state = self._load_state()
        state.budget_tokens = self.llm.budget_tokens
        state.total_prompt_tokens = self.llm.prompt_tokens
        state.total_completion_tokens = self.llm.completion_tokens
        if self.llm.tokens_used >= self.llm.budget_tokens:
            state.budget_exhausted = True
        run_started_at = time.monotonic()
        if state.status == "queued":
            state.status = "running"
            self._state_path.write_text(state.model_dump_json(indent=2))

        started = PipelineEvent("run_started", {"run_id": state.run_id})
        self._append_trace(started.event, started.data, timestamp=started.timestamp)
        yield started

        for stage_name in self.STAGE_ORDER:
            ss = self._stage_state(state, stage_name)
            current_hash = self._compute_input_hash(stage_name)

            # Caching check: if done and input hash matches, skip!
            if ss.status == StageStatus.DONE and ss.input_hash == current_hash:
                log.info("Skipping cached stage with matching input hash: %s", stage_name)
                skipped = PipelineEvent(
                    "stage_skipped", {"stage": stage_name, "input_hash": current_hash}
                )
                self._append_trace(skipped.event, skipped.data, timestamp=skipped.timestamp)
                yield skipped
                continue

            if self.llm.tokens_used >= self.llm.budget_tokens:
                budget_error = BudgetExhausted(
                    self.llm.tokens_used,
                    self.llm.budget_tokens,
                )
                mark_budget_exhausted(
                    self.run_dir,
                    state,
                    stage_name,
                    self.llm,
                    self.settings,
                )
                reached = PipelineEvent(
                    "budget_reached",
                    {
                        "reason_code": "budget_exhausted",
                        "stage": stage_name,
                        "tokens_used": budget_error.tokens_used,
                        "budget_tokens": budget_error.budget_tokens,
                    },
                )
                self._append_trace(reached.event, reached.data, timestamp=reached.timestamp)
                yield reached
                break

            # If input changed, invalidate this stage and all downstream stages
            if ss.input_hash and ss.input_hash != current_hash:
                log.info(
                    "Input hash changed for stage %s; invalidating downstream cache", stage_name
                )
                start_idx = self.STAGE_ORDER.index(stage_name)
                for downstream in self.STAGE_ORDER[start_idx:]:
                    d_ss = self._stage_state(state, downstream)
                    d_ss.status = StageStatus.PENDING
                    d_ss.input_hash = None

            # Mark running
            ss.status = StageStatus.RUNNING
            ss.error = None
            ss.error_code = None
            ss.degradation_reason = None
            ss.input_hash = current_hash
            state.blocked = False
            state.interrupted = False
            state.failed_stage = None
            state.failed_reason_code = None
            state.failed_reason = None
            self._save_state(state)
            started = PipelineEvent("stage_started", {"stage": stage_name})
            self._append_trace(started.event, started.data, timestamp=started.timestamp)
            yield started

            remaining_run_seconds = self.settings.run_timeout_seconds - (
                time.monotonic() - run_started_at
            )
            if remaining_run_seconds <= 0:
                timeout_code = "run_timeout"
                timeout_reason = "Run wall-clock budget expired before this stage could start."
                ss.status = StageStatus.FAILED
                ss.error = timeout_reason
                ss.error_code = timeout_code
                state.blocked = True
                self._save_state(state)
                failed = PipelineEvent(
                    "stage_failed",
                    {
                        "stage": stage_name,
                        "error": timeout_reason,
                        "status": state.status,
                        "reason_code": timeout_code,
                    },
                )
                self._append_trace(failed.event, failed.data, timestamp=failed.timestamp)
                yield failed
                break

            timeout_is_run_budget = remaining_run_seconds <= self.settings.stage_timeout_seconds
            timeout_seconds = min(self.settings.stage_timeout_seconds, remaining_run_seconds)
            timeout_context = asyncio.timeout(timeout_seconds)
            try:
                async with timeout_context:
                    async for event in self._run_stage(stage_name, state):
                        self._append_trace(event.event, event.data, timestamp=event.timestamp)
                        yield event

                if ss.status != StageStatus.DEGRADED:
                    ss.status = StageStatus.DONE
                state.total_prompt_tokens = self.llm.prompt_tokens
                state.total_completion_tokens = self.llm.completion_tokens
                self._save_state(state)
                completed = PipelineEvent(
                    "stage_done",
                    {
                        "stage": stage_name,
                        "status": ss.status.value,
                        "degradation_reason": ss.degradation_reason,
                    },
                )
                self._append_trace(completed.event, completed.data, timestamp=completed.timestamp)
                yield completed

            except asyncio.CancelledError:
                if ss.status == StageStatus.RUNNING:
                    ss.status = StageStatus.PENDING
                    ss.error = f"Run interrupted while stage '{stage_name}' was running."
                    ss.error_code = "interrupted"
                state.interrupted = True
                state.cancelled = False
                state.blocked = False
                self._save_state(state)
                interrupted = PipelineEvent(
                    "run_interrupted",
                    {
                        "stage": stage_name,
                        "error": ss.error or "Run interrupted before the pipeline completed.",
                        "reason_code": "interrupted",
                    },
                )
                self._append_trace(
                    interrupted.event,
                    interrupted.data,
                    timestamp=interrupted.timestamp,
                )
                raise

            except BudgetExhausted as exc:
                mark_budget_exhausted(
                    self.run_dir,
                    state,
                    stage_name,
                    self.llm,
                    self.settings,
                )
                reached = PipelineEvent(
                    "budget_reached",
                    {
                        "reason_code": "budget_exhausted",
                        "stage": stage_name,
                        "tokens_used": exc.tokens_used,
                        "budget_tokens": exc.budget_tokens,
                    },
                )
                self._append_trace(reached.event, reached.data, timestamp=reached.timestamp)
                yield reached
                break

            except TimeoutError as exc:
                if not timeout_context.expired():
                    timeout_code = "stage_failed"
                    timeout_reason = (
                        f"Stage '{stage_name}' raised an unexpected timeout: "
                        f"{str(exc) or 'no details provided'}"
                    )
                elif timeout_is_run_budget:
                    timeout_code = "run_timeout"
                    timeout_reason = (
                        f"Run wall-clock budget of {self.settings.run_timeout_seconds:g} "
                        f"seconds expired during stage '{stage_name}'."
                    )
                else:
                    timeout_code = "stage_timeout"
                    timeout_reason = (
                        f"Stage '{stage_name}' exceeded its "
                        f"{self.settings.stage_timeout_seconds:g}-second time limit."
                    )
                ss.status = StageStatus.FAILED
                ss.error = timeout_reason
                ss.error_code = timeout_code
                state.blocked = True
                self._save_state(state)
                log.warning("%s", timeout_reason)
                failed = PipelineEvent(
                    "stage_failed",
                    {
                        "stage": stage_name,
                        "error": timeout_reason,
                        "status": state.status,
                        "reason_code": timeout_code,
                    },
                )
                self._append_trace(failed.event, failed.data, timestamp=failed.timestamp)
                yield failed
                break

            except Exception as exc:
                ss.status = StageStatus.FAILED
                ss.error = str(exc)
                ss.error_code = "stage_failed"
                if (self.run_dir / "cancelled.flag").exists():
                    state.cancelled = True
                else:
                    state.blocked = True
                self._save_state(state)
                log.exception("Stage %s failed: %s", stage_name, exc)
                failed_event = "run_cancelled" if state.cancelled else "stage_failed"
                failed = PipelineEvent(
                    failed_event,
                    {
                        "stage": stage_name,
                        "error": str(exc),
                        "status": state.status,
                        "reason_code": "cancelled" if state.cancelled else "stage_failed",
                    },
                )
                self._append_trace(failed.event, failed.data, timestamp=failed.timestamp)
                yield failed
                break

        finished = PipelineEvent(
            "run_finished",
            {
                "run_id": state.run_id,
                "blocked": state.blocked,
                "warn": state.warn,
                "status": state.status,
                "failed_stage": state.failed_stage,
                "failed_reason_code": state.failed_reason_code,
                "failed_reason": state.failed_reason,
                "completion_reason": state.completion_reason,
                "budget_exhausted": state.budget_exhausted,
                "budget_exhausted_stage": state.budget_exhausted_stage,
                "tokens_used": state.total_prompt_tokens + state.total_completion_tokens,
                "budget_tokens": state.budget_tokens,
            },
        )
        self._append_trace(finished.event, finished.data, timestamp=finished.timestamp)
        yield finished

    async def _run_stage(self, stage_name: str, state: RunState) -> AsyncIterator[PipelineEvent]:
        """Dispatch to real stage runner with full disk persistence and checkpoint handling."""
        brief = ""
        brief_path = self.run_dir / "brief.txt"
        if brief_path.exists():
            brief = brief_path.read_text(encoding="utf-8")

        docs_dir = self.run_dir / "docs"
        docs = load_directory(docs_dir) if docs_dir.exists() else []

        if stage_name == "intake":
            yield PipelineEvent(
                "log", {"msg": f"Profiling {len(docs)} documents and extracting requirements…"}
            )
            yield PipelineEvent("meter", {"stage": "intake", "value": 0.25})

            intake_stage = IntakeInterviewerStage()
            intake_input = IntakeInput(
                brief=brief,
                documents=docs,
                auto_mode=self.auto_intake,
                answer_callback=None if self.auto_intake else _prompt_intake_questions,
            )
            out = await intake_stage.run(
                intake_input,
                run_dir=self.run_dir,
                client=self.llm,
                settings=self.settings,
            )

            reqs = out.requirements
            yield PipelineEvent("meter", {"stage": "intake", "value": 0.90})

            # Checkpoint handling:
            if self.review_requirements:
                approval_file = self.run_dir / "approval.json"
                if not approval_file.exists():
                    state.paused_at_checkpoint = True
                    self._save_state(state)
                    yield PipelineEvent(
                        "checkpoint_paused",
                        {
                            "stage": "intake",
                            "requirements": reqs.model_dump(),
                        },
                    )
                    yield PipelineEvent(
                        "log",
                        {"msg": "Checkpoint: Paused for human review. Call /approve to continue."},
                    )

                    # Await approval or cancellation
                    while not approval_file.exists():
                        if (self.run_dir / "cancelled.flag").exists():
                            raise RuntimeError("Run was cancelled by user.")
                        await asyncio.sleep(0.5)

                    state.paused_at_checkpoint = False
                    state.approved = True
                    self._save_state(state)
                    yield PipelineEvent("checkpoint_resumed", {"approved_by": "human"})
                else:
                    yield PipelineEvent(
                        "log", {"msg": "Requirements already approved by human reviewer."}
                    )
            else:
                yield PipelineEvent("log", {"msg": "Checkpoint skipped."})

            yield PipelineEvent("meter", {"stage": "intake", "value": 1.0})

        elif stage_name == "groundability":
            yield PipelineEvent(
                "log", {"msg": "Building hybrid retrieval index and running groundability guard…"}
            )
            yield PipelineEvent("meter", {"stage": "groundability", "value": 0.3})

            req_file = self.run_dir / "requirements.json"
            reqs = (
                Requirements.model_validate_json(req_file.read_text())
                if req_file.exists()
                else Requirements(scope=brief, audience="general", tone="professional")
            )

            chunks = chunk_documents(docs) if docs else []
            retriever = await HybridRetriever.build(
                chunks=chunks,
                client=self.llm,
                embed_model=self.settings.role_config("embed").model,
                trace_dir=self.run_dir,
            )
            retriever.save(self.run_dir)

            guard = GroundabilityGuardStage()
            guard_out = await guard.run(
                GroundabilityInput(requirements=reqs, retriever=retriever),
                run_dir=self.run_dir,
                client=self.llm,
                settings=self.settings,
            )
            (self.run_dir / "requirements.json").write_text(
                guard_out.updated_requirements.model_dump_json(indent=2),
                encoding="utf-8",
            )
            requirement_lines = [
                f"# Agent Requirements: {guard_out.updated_requirements.scope}",
                f"- **Audience**: {guard_out.updated_requirements.audience}",
                f"- **Tone**: {guard_out.updated_requirements.tone}",
                "",
                "## Must Answer Topics:",
                *[f"- {topic}" for topic in guard_out.updated_requirements.must_answer_topics],
                "",
                "## Must Refuse Topics:",
                *[f"- {topic}" for topic in guard_out.updated_requirements.must_refuse_topics],
                "",
                "## Open Risks:",
                *[f"- {risk}" for risk in guard_out.updated_requirements.open_risks],
            ]
            dialogue_path = self.run_dir / "intake_dialogue.json"
            if dialogue_path.exists():
                try:
                    dialogue = json.loads(dialogue_path.read_text(encoding="utf-8"))
                    requirement_lines.extend(
                        [
                            "",
                            "## Intake dialogue",
                            f"- **Answer source**: {dialogue.get('source', 'unknown')}",
                            f"- **Question limit**: {dialogue.get('max_questions', 5)}",
                        ]
                    )
                    questions_by_id = {
                        item.get("id"): item
                        for item in dialogue.get("questions", [])
                        if isinstance(item, dict)
                    }
                    for question_id, question in questions_by_id.items():
                        answer = dialogue.get("answers", {}).get(question_id, "")
                        requirement_lines.extend(
                            [
                                f"- **Q:** {question.get('question', '')}",
                                f"  **A:** {answer or 'No answer provided.'}",
                            ]
                        )
                except (OSError, ValueError, TypeError) as exc:
                    log.warning("Could not append intake dialogue to requirements.md: %s", exc)
            (self.run_dir / "requirements.md").write_text(
                "\n".join(requirement_lines),
                encoding="utf-8",
            )
            state.blocked = guard_out.summary.blocked
            state.warn = guard_out.summary.warn
            if guard_out.summary.warn:
                unsupported = [
                    topic.topic
                    for topic in guard_out.summary.topics
                    if topic.status == CoverageStatus.UNSUPPORTED
                ]
                groundability_state = self._stage_state(state, "groundability")
                groundability_state.status = StageStatus.DEGRADED
                groundability_state.degradation_reason = (
                    "Unsupported topics: " + ", ".join(unsupported)
                    if unsupported
                    else "Groundability reported an open risk."
                )
            self._save_state(state)

            yield PipelineEvent("meter", {"stage": "groundability", "value": 1.0})
            unsupported_names = [
                topic.topic
                for topic in guard_out.summary.topics
                if topic.status == CoverageStatus.UNSUPPORTED
            ]
            if unsupported_names:
                yield PipelineEvent(
                    "log",
                    {
                        "msg": (
                            "Groundability warning: unsupported topics: "
                            f"{', '.join(unsupported_names)}"
                        )
                    },
                )
            yield PipelineEvent(
                "log",
                {
                    "msg": (
                        "Groundability check complete: "
                        f"{len(guard_out.summary.topics)} topics examined."
                    )
                },
            )

        elif stage_name == "generator":
            yield PipelineEvent("log", {"msg": "Drafting agent definition and validating tools…"})
            yield PipelineEvent("meter", {"stage": "generator", "value": 0.5})

            req_file = self.run_dir / "requirements.json"
            reqs = (
                Requirements.model_validate_json(req_file.read_text())
                if req_file.exists()
                else Requirements(scope=brief, audience="general", tone="professional")
            )

            ground_file = self.run_dir / "groundability.json"
            summary = (
                GroundabilitySummary.model_validate_json(ground_file.read_text())
                if ground_file.exists()
                else GroundabilitySummary()
            )

            gen_stage = AgentGeneratorStage()
            agent_def = await gen_stage.run(
                GeneratorInput(
                    requirements=reqs,
                    groundability=summary,
                    documents=docs,
                    iteration=0,
                ),
                run_dir=self.run_dir,
                client=self.llm,
                settings=self.settings,
            )

            # Persist agent_final.json
            (self.run_dir / "agent_final.json").write_text(agent_def.model_dump_json(indent=2))
            yield PipelineEvent("meter", {"stage": "generator", "value": 1.0})
            yield PipelineEvent(
                "log",
                {
                    "msg": (
                        f"Agent {agent_def.name} generated with "
                        f"{len(agent_def.tools)} verified tools."
                    )
                },
            )

        elif stage_name == "eval_generator":
            yield PipelineEvent(
                "log", {"msg": "Generating evaluation suite with factual citations…"}
            )
            yield PipelineEvent("meter", {"stage": "eval_generator", "value": 0.4})

            req_file = self.run_dir / "requirements.json"
            reqs = (
                Requirements.model_validate_json(req_file.read_text())
                if req_file.exists()
                else Requirements(scope=brief, audience="general", tone="professional")
            )

            ground_file = self.run_dir / "groundability.json"
            summary = (
                GroundabilitySummary.model_validate_json(ground_file.read_text())
                if ground_file.exists()
                else GroundabilitySummary()
            )

            eval_stage = EvalGeneratorStage()
            retriever = HybridRetriever.load(self.run_dir)
            agent_path = self.run_dir / "agent_final.json"
            agent = AgentDefinition.model_validate_json(agent_path.read_text())
            evalset = await eval_stage.run(
                EvalGeneratorInput(
                    requirements=reqs,
                    documents=docs,
                    retriever=retriever,
                    target_count=self.settings.max_eval_cases,
                    tool_names=[tool.name for tool in agent.tools],
                ),
                run_dir=self.run_dir,
                client=self.llm,
                settings=self.settings,
            )
            if evalset.quality_stats.warning:
                state.warn = True
                eval_stage_state = self._stage_state(state, "eval_generator")
                eval_stage_state.status = StageStatus.DEGRADED
                eval_stage_state.degradation_reason = evalset.quality_stats.warning
                self._save_state(state)
                yield PipelineEvent(
                    "log",
                    {"msg": f"Eval quality warning: {evalset.quality_stats.warning}"},
                )
            yield PipelineEvent("meter", {"stage": "eval_generator", "value": 1.0})
            yield PipelineEvent("log", {"msg": f"Generated {len(evalset.cases)} evaluation cases."})

        elif stage_name == "optimizer":
            yield PipelineEvent(
                "log", {"msg": "Running critic-optimizer loop on real model outputs…"}
            )
            yield PipelineEvent("meter", {"stage": "optimizer", "value": 0.2})

            agent_path = self.run_dir / "agent_final.json"
            if not agent_path.exists():
                agent_path = self.run_dir / "agent_v0.json"
            agent_def = AgentDefinition.model_validate_json(agent_path.read_text())

            eval_path = self.run_dir / "evalset.json"
            if not eval_path.exists():
                raise RuntimeError("Cannot run the judge: evalset.json is missing.")
            eval_raw = json.loads(eval_path.read_text(encoding="utf-8"))
            raw_cases = eval_raw.get("cases", [])
            if not isinstance(raw_cases, list):
                raise RuntimeError("evalset.json must contain a cases array.")
            selected_cases = select_profile_cases(raw_cases, self.profile)
            (self.run_dir / "profile_selection.json").write_text(
                json.dumps(
                    {
                        "profile": self.profile.name,
                        "scored_case_count": len(selected_cases),
                        "full_eval_case_count": len(raw_cases),
                        "case_ids": [case.get("id") for case in selected_cases],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            retriever = HybridRetriever.load(self.run_dir)

            async def evaluate_agent(
                definition: AgentDefinition,
            ) -> tuple[list[JudgeCaseInput], dict[str, list[JudgeCitation]]]:
                evaluated_cases: list[JudgeCaseInput] = []
                citations_by_case: dict[str, list[JudgeCitation]] = {}

                for idx, case in enumerate(selected_cases):
                    raw_case_id = case.get("id", case.get("case_id"))
                    if raw_case_id is None:
                        case_id = f"case-{idx + 1:03d}"
                    elif isinstance(raw_case_id, str) and raw_case_id.strip():
                        case_id = raw_case_id
                    else:
                        raise RuntimeError(f"Eval case {idx + 1} has an invalid case ID.")
                    raw_question = case.get("question", "")
                    if not isinstance(raw_question, str) or not raw_question.strip():
                        raise RuntimeError(f"Eval case {case_id} has no question.")
                    question = raw_question
                    raw_expected = case.get("expected_answer", "")
                    if not isinstance(raw_expected, str):
                        raise RuntimeError(f"Eval case {case_id} has a non-string expected answer.")
                    expected = raw_expected
                    raw_expected_tools = case.get("expected_tool_calls", [])
                    if not isinstance(raw_expected_tools, list):
                        raise RuntimeError(f"Eval case {case_id} has invalid expected tool calls.")
                    expected_tool_calls = [
                        tool for tool in raw_expected_tools if isinstance(tool, str)
                    ]
                    if len(expected_tool_calls) != len(raw_expected_tools):
                        raise RuntimeError(f"Eval case {case_id} has invalid expected tool calls.")
                    runner = ChatRunner(
                        definition=definition,
                        retriever=retriever,
                        client=self.llm,
                        model=self.settings.role_config("chat").model,
                        role_config=self.settings.role_config("chat"),
                        trace_dir=self.run_dir,
                        trace_stage="optimizer_agent",
                        trace_iteration=definition.iteration,
                        trace_case_id=case_id,
                    )
                    must_refuse = bool(
                        case.get("must_refuse")
                        or case.get("is_out_of_scope")
                        or case.get("out_of_scope")
                    )
                    retrieved = await retriever.retrieve(
                        question,
                        client=self.llm,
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

                    response = await runner.chat(question)
                    cited_ids = {citation.chunk_id for citation in response.contract.citations}
                    citation_indices = [
                        index
                        for index, citation in enumerate(judge_citations)
                        if citation.chunk_id in cited_ids
                    ]
                    evaluated_cases.append(
                        JudgeCaseInput(
                            case_id=case_id,
                            question=question,
                            expected_answer=expected,
                            actual_answer=response.contract.answer,
                            citation_indices=citation_indices,
                            out_of_scope=must_refuse,
                            is_adversarial=bool(case.get("is_adversarial")),
                            expected_tool_calls=expected_tool_calls,
                            actual_tool_calls=response.contract.tool_calls_made,
                            supported_topics=[
                                topic.topic
                                for topic in definition.groundability_summary.topics
                                if str(topic.status).upper() != "UNSUPPORTED"
                            ],
                        )
                    )
                return evaluated_cases, citations_by_case

            cases_input, citations_map = await evaluate_agent(agent_def)

            yield PipelineEvent("meter", {"stage": "optimizer", "value": 0.6})

            best_agent, changelog = await run_optimizer(
                agent=agent_def,
                cases=cases_input,
                citations_per_case=citations_map,
                llm=self.llm,
                output_dir=self.run_dir,
                use_llm_rubric=True,
                judge_model=self.settings.role_config("judge").model,
                agent_evaluator=evaluate_agent,
                ci_seed=42,
                max_iterations=min(
                    self.profile.optimizer_rounds,
                    self.settings.max_optimizer_iterations,
                ),
                improvement_threshold=self.settings.improvement_threshold,
                judge_positions=self.profile.judge_positions,
                skip_deterministic_refusals=self.profile.skip_deterministic_refusals,
            )

            # Generate report.md
            scorecard_path = self.run_dir / "scorecard.json"
            scorecard = None
            if scorecard_path.exists():
                from forgeai.core.models import Scorecard

                scorecard = Scorecard.model_validate_json(scorecard_path.read_text())

            judge_report_path = self.run_dir / "judge_report.json"
            if not judge_report_path.exists():
                judge_report_path = self.run_dir / "iter_1" / "judge_report.json"
            judge_data = (
                json.loads(judge_report_path.read_text()) if judge_report_path.exists() else None
            )

            generate_markdown_report(
                run_dir=self.run_dir,
                agent_name=best_agent.name,
                scorecard=scorecard,
                judge_data=judge_data,
                changelog_data=[c.model_dump() for c in changelog],
                builder_model=self.settings.role_config("builder").model,
                judge_model=self.settings.role_config("judge").model,
            )

            yield PipelineEvent("meter", {"stage": "optimizer", "value": 1.0})
            yield PipelineEvent("log", {"msg": "Optimizer complete and report.md generated."})
