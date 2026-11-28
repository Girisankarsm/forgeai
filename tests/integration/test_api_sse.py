"""Integration tests for the canonical FastAPI run and SSE routes."""

import json
import os
from pathlib import Path

import httpx
import pytest

import forgeai.api.main as api_module
from forgeai.llm.fake import FakeLLMClient
from forgeai.orchestrator.orchestrator import PipelineEvent
from forgeai.settings import Settings


class _CompletedOrchestrator:
    def __init__(self, *, run_dir: Path, **_kwargs):
        self.run_dir = run_dir

    async def run(self):
        events = [
            PipelineEvent("run_started", {"run_id": self.run_dir.name}),
            PipelineEvent("stage_started", {"stage": "intake"}),
            PipelineEvent("log", {"msg": "test run"}),
            PipelineEvent("stage_done", {"stage": "intake"}),
            PipelineEvent(
                "run_finished",
                {"run_id": self.run_dir.name, "blocked": False, "warn": False},
            ),
        ]
        trace = self.run_dir / "trace.jsonl"
        for event in events:
            with trace.open("a", encoding="utf-8") as file:
                file.write(
                    json.dumps(
                        {
                            "id": str(event.timestamp),
                            "timestamp": event.timestamp,
                            "event": event.event,
                            "data": event.data,
                        }
                    )
                    + "\n"
                )
            yield event


def _configure_test_runtime(monkeypatch, runs_dir: Path) -> None:
    monkeypatch.setenv("FORGE_ENV", "test")
    settings = Settings(runs_dir=runs_dir)
    monkeypatch.setattr(api_module, "get_settings", lambda: settings)
    monkeypatch.setattr(api_module, "OllamaClient", lambda **_kwargs: FakeLLMClient())
    monkeypatch.setattr(api_module, "Orchestrator", _CompletedOrchestrator)
    monkeypatch.setattr(api_module, "verify_llm_production_guard", lambda _client: None)


@pytest.mark.asyncio
async def test_api_start_build_and_get(tmp_path, monkeypatch):
    _configure_test_runtime(monkeypatch, tmp_path)
    transport = httpx.ASGITransport(app=api_module.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/runs",
            data={
                "brief": "A helpful assistant for customer questions regarding returns.",
                "builder_model": "llama3.1:8b",
                "judge_model": "qwen2.5:7b",
                "budget_tokens": "200000",
                "max_rounds": "2",
            },
            files={"files": ("sample.txt", b"Returns must be initiated within 30 days.")},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "running"
        run_id = data["run_id"]
        await api_module._ACTIVE_TASKS[run_id]

        run_response = await client.get(f"/api/runs/{run_id}")
        assert run_response.status_code == 200
        run_data = run_response.json()
        assert run_data["run_id"] == run_id
        assert run_data["budget_tokens"] == 200000
        assert "sample.txt" in run_data["files"]


@pytest.mark.asyncio
async def test_api_stream_replays_completed_run(tmp_path, monkeypatch):
    _configure_test_runtime(monkeypatch, tmp_path)
    transport = httpx.ASGITransport(app=api_module.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        created = await client.post(
            "/api/runs",
            data={"brief": "Internal IT helpdesk bot for password and access requests."},
        )
        run_id = created.json()["run_id"]
        await api_module._ACTIVE_TASKS[run_id]

        response = await client.get(f"/api/runs/{run_id}/events")

    assert response.status_code == 200
    assert "event: stage_started" in response.text
    assert "event: run_finished" in response.text
    assert response.text.count("event: stage_started") == 1


@pytest.mark.asyncio
async def test_api_rejects_duplicate_documents_and_rounds_above_three(tmp_path, monkeypatch):
    _configure_test_runtime(monkeypatch, tmp_path)
    transport = httpx.ASGITransport(app=api_module.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        duplicate = await client.post(
            "/api/runs",
            data={"brief": "A long enough brief to validate uploads."},
            files=[
                ("files", ("policy.md", b"first", "text/markdown")),
                ("files", ("policy.md.pdf", b"second", "application/pdf")),
            ],
        )
        assert duplicate.status_code == 422
        assert "Duplicate documents" in duplicate.text
        assert not list(tmp_path.iterdir())

        invalid_rounds = await client.post(
            "/api/runs",
            data={
                "brief": "A long enough brief for checking optimizer bounds.",
                "max_rounds": "4",
            },
        )
        assert invalid_rounds.status_code == 422


@pytest.mark.asyncio
async def test_approval_is_only_recorded_when_run_is_paused(tmp_path, monkeypatch):
    _configure_test_runtime(monkeypatch, tmp_path)
    run_id = "run_waiting_for_approval"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    (run_dir / "run_state.json").write_text(
        json.dumps({"paused_at_checkpoint": True, "approved": False}),
        encoding="utf-8",
    )
    transport = httpx.ASGITransport(app=api_module.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        approved = await client.post(f"/api/runs/{run_id}/approve")
        status = await client.get(f"/api/runs/{run_id}")
        assert approved.status_code == 200
        assert status.json()["approved"] is True
        approval = json.loads((run_dir / "approval.json").read_text(encoding="utf-8"))
        assert approval["event"] == "human_approval"
        assert any(
            json.loads(line).get("event") == "human_approval"
            for line in (run_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines()
        )

        unpaused = await client.post(f"/api/runs/{run_id}/approve")
        assert unpaused.status_code == 409


def test_document_content_change_invalidates_stage_input_hash(tmp_path):
    from forgeai.orchestrator.orchestrator import Orchestrator

    run_dir = tmp_path / "test_run_caching"
    run_dir.mkdir(parents=True)
    (run_dir / "brief.txt").write_text("Test assistant brief")
    docs_dir = run_dir / "docs"
    docs_dir.mkdir()
    document = docs_dir / "test.txt"
    document.write_text("Annual leave entitlement is 24 working days.")

    settings = Settings()
    orchestrator = Orchestrator(run_dir, FakeLLMClient(), settings, resume=True)
    original_hash = orchestrator._compute_input_hash("generator")
    original_mtime = document.stat().st_mtime_ns
    document.write_text("Annual leave entitlement is 25 working days.")
    os.utime(document, ns=(original_mtime, original_mtime))
    changed_hash = orchestrator._compute_input_hash("generator")

    assert changed_hash != original_hash
