from __future__ import annotations

import json

import pytest

from forgeai.llm.base import Message
from forgeai.llm.fake import FakeLLMClient
from forgeai.llm.tracing import traced_complete
from forgeai.orchestrator.orchestrator import Orchestrator, PipelineEvent
from forgeai.settings import Settings


@pytest.mark.asyncio
async def test_budget_exhaustion_stops_calls_and_completes_with_warning(
    tmp_path, monkeypatch
):
    run_dir = tmp_path / "budget_stop"
    run_dir.mkdir()
    (run_dir / "brief.txt").write_text("A short test brief.", encoding="utf-8")
    client = FakeLLMClient()
    client.enqueue("response " * 497)
    settings = Settings(runs_dir=tmp_path).model_copy(update={"default_token_budget": 500})
    orchestrator = Orchestrator(run_dir, client, settings, resume=False)

    async def stage_with_two_calls(stage_name, _state):
        (run_dir / "artifact_from_intake.txt").write_text("preserved", encoding="utf-8")
        messages = [Message(role="user", content="one two three")]
        for _ in range(2):
            await traced_complete(
                orchestrator.llm,
                messages,
                model="fake",
                temperature=0.0,
                timeout=1.0,
                stage=stage_name,
                role="builder",
                run_dir=run_dir,
            )
        yield PipelineEvent("log", {"msg": "stage complete"})

    monkeypatch.setattr(orchestrator, "_run_stage", stage_with_two_calls)

    events = [event async for event in orchestrator.run()]
    state = json.loads((run_dir / "run_state.json").read_text(encoding="utf-8"))
    usage = json.loads((run_dir / "budget_usage.json").read_text(encoding="utf-8"))

    assert len(client.calls) == 1
    assert usage["tokens_used"] == 500
    assert state["status"] == "completed_with_warnings"
    assert state["completion_reason"] == "budget_exhausted"
    assert state["budget_exhausted_stage"] == "intake"
    assert state["stages"][0]["status"] == "degraded"
    assert state["stages"][1]["status"] == "skipped"
    assert (run_dir / "artifact_from_intake.txt").read_text(encoding="utf-8") == "preserved"
    assert (run_dir / "report.md").is_file()
    report = (run_dir / "report.md").read_text(encoding="utf-8")
    assert "**Stage cut short**: `intake`" in report
    assert "**Tokens used / budget**: 500 / 500" in report
    reached = next(event for event in events if event.event == "budget_reached")
    assert reached.data["reason_code"] == "budget_exhausted"
    assert events[-1].data["status"] == "completed_with_warnings"
