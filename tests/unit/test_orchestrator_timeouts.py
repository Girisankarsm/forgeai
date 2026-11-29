from __future__ import annotations

import asyncio
import json

import pytest

from forgeai.llm.base import LLMResponse, Message
from forgeai.llm.fake import FakeLLMClient
from forgeai.orchestrator.orchestrator import Orchestrator
from forgeai.settings import Settings


class StalledClient(FakeLLMClient):
    async def complete(
        self,
        messages: list[Message],
        *,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        timeout: float = 60.0,
        response_format=None,
    ) -> LLMResponse:
        await asyncio.Event().wait()
        raise AssertionError("unreachable")


class CancellableStalledClient(StalledClient):
    def __init__(self) -> None:
        super().__init__()
        self.started = asyncio.Event()

    async def complete(self, *args, **kwargs) -> LLMResponse:
        self.started.set()
        return await super().complete(*args, **kwargs)


def _settings(tmp_path, *, stage_timeout: float, run_timeout: float) -> Settings:
    return Settings(
        runs_dir=tmp_path,
        stage_timeout_seconds=stage_timeout,
        run_timeout_seconds=run_timeout,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stage_timeout", "run_timeout", "expected_code"),
    [(0.02, 5.0, "stage_timeout"), (5.0, 0.02, "run_timeout")],
)
async def test_stalled_call_fails_with_the_expired_budget(
    tmp_path, stage_timeout: float, run_timeout: float, expected_code: str
):
    run_dir = tmp_path / "run_timeout"
    run_dir.mkdir()
    (run_dir / "brief.txt").write_text("Build a policy assistant.", encoding="utf-8")
    (run_dir / "artifact-so-far.txt").write_text("preserve", encoding="utf-8")
    orchestrator = Orchestrator(
        run_dir=run_dir,
        llm=StalledClient(),
        settings=_settings(
            tmp_path,
            stage_timeout=stage_timeout,
            run_timeout=run_timeout,
        ),
        resume=False,
    )

    events = [event async for event in orchestrator.run()]
    failed = next(event for event in events if event.event == "stage_failed")
    persisted = json.loads((run_dir / "run_state.json").read_text(encoding="utf-8"))

    assert failed.data["reason_code"] == expected_code
    expected_message = "time limit" if expected_code == "stage_timeout" else "wall-clock budget"
    assert expected_message in failed.data["error"]
    assert persisted["status"] == "failed"
    assert persisted["stages"][0]["status"] == "failed"
    assert persisted["stages"][0]["error_code"] == expected_code
    assert (run_dir / "artifact-so-far.txt").read_text(encoding="utf-8") == "preserve"


@pytest.mark.asyncio
async def test_timed_out_stage_is_retried_on_resume(tmp_path):
    run_dir = tmp_path / "run_resume_timeout"
    run_dir.mkdir()
    (run_dir / "brief.txt").write_text("Build a policy assistant.", encoding="utf-8")
    first = Orchestrator(
        run_dir=run_dir,
        llm=StalledClient(),
        settings=_settings(tmp_path, stage_timeout=0.02, run_timeout=5.0),
        resume=False,
    )
    async for _ in first.run():
        pass

    client = FakeLLMClient()
    client.enqueue(
        json.dumps(
            {
                "questions": [],
                "inferred_scope": "Policy assistant",
                "inferred_audience": "Employees",
                "inferred_tone": "Concise",
                "candidate_must_answer": ["leave policy"],
                "candidate_must_refuse": [],
            }
        )
    )
    resumed = Orchestrator(
        run_dir=run_dir,
        llm=client,
        settings=_settings(tmp_path, stage_timeout=5.0, run_timeout=10.0),
        resume=True,
    )
    events = []
    generator = resumed.run()
    try:
        async for event in generator:
            events.append(event)
            if event.event == "stage_done" and event.data.get("stage") == "intake":
                break
    finally:
        await generator.aclose()

    assert any(
        event.event == "stage_started" and event.data.get("stage") == "intake" for event in events
    )
    state = json.loads((run_dir / "run_state.json").read_text(encoding="utf-8"))
    assert state["stages"][0]["status"] == "done"


@pytest.mark.asyncio
async def test_cancelled_stage_is_persisted_as_interrupted_and_resumable(tmp_path):
    run_dir = tmp_path / "run_interrupted"
    run_dir.mkdir()
    (run_dir / "brief.txt").write_text("Build a policy assistant.", encoding="utf-8")
    (run_dir / "artifact-so-far.txt").write_text("preserve", encoding="utf-8")
    client = CancellableStalledClient()
    orchestrator = Orchestrator(
        run_dir=run_dir,
        llm=client,
        settings=_settings(tmp_path, stage_timeout=5.0, run_timeout=10.0),
        resume=False,
    )

    async def consume_run():
        return [event async for event in orchestrator.run()]

    task = asyncio.create_task(consume_run())
    await asyncio.wait_for(client.started.wait(), timeout=1.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    state = json.loads((run_dir / "run_state.json").read_text(encoding="utf-8"))
    trace = [
        json.loads(line)
        for line in (run_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert state["status"] == "interrupted"
    assert state["interrupted"] is True
    assert state["stages"][0]["status"] == "pending"
    assert state["stages"][0]["error_code"] == "interrupted"
    assert "interrupted" in state["stages"][0]["error"].lower()
    assert any(entry.get("event") == "run_interrupted" for entry in trace)
    assert (run_dir / "artifact-so-far.txt").read_text(encoding="utf-8") == "preserve"

    resume_client = FakeLLMClient()
    resume_client.enqueue(
        json.dumps(
            {
                "questions": [],
                "inferred_scope": "Policy assistant",
                "inferred_audience": "Employees",
                "inferred_tone": "Concise",
                "candidate_must_answer": ["leave policy"],
                "candidate_must_refuse": [],
            }
        )
    )
    resumed = Orchestrator(
        run_dir=run_dir,
        llm=resume_client,
        settings=_settings(tmp_path, stage_timeout=5.0, run_timeout=10.0),
        resume=True,
    )
    resumed_events = []
    generator = resumed.run()
    try:
        async for event in generator:
            resumed_events.append(event)
            if event.event == "stage_done" and event.data.get("stage") == "intake":
                break
    finally:
        await generator.aclose()

    assert any(
        event.event == "stage_started" and event.data.get("stage") == "intake"
        for event in resumed_events
    )
    assert (
        json.loads((run_dir / "run_state.json").read_text(encoding="utf-8"))["stages"][0]["status"]
        == "done"
    )


@pytest.mark.asyncio
async def test_stage_timeout_error_is_not_mislabeled_as_budget_expiry(tmp_path, monkeypatch):
    run_dir = tmp_path / "internal_timeout"
    run_dir.mkdir()
    (run_dir / "brief.txt").write_text("Build a policy assistant.", encoding="utf-8")
    orchestrator = Orchestrator(
        run_dir=run_dir,
        llm=FakeLLMClient(),
        settings=_settings(tmp_path, stage_timeout=5.0, run_timeout=10.0),
        resume=False,
    )

    async def stage_raises_timeout(*_args):
        raise TimeoutError("provider timed out")
        yield

    monkeypatch.setattr(orchestrator, "_run_stage", stage_raises_timeout)
    events = [event async for event in orchestrator.run()]
    failed = next(event for event in events if event.event == "stage_failed")

    assert failed.data["reason_code"] == "stage_failed"
    assert failed.data["error"] == "Stage 'intake' raised an unexpected timeout: provider timed out"
