"""Persistence integration tests for run event replay and chat sessions."""

import asyncio
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

import forgeai.api.main as api_module
from forgeai.core.models import AgentDefinition, RetrievalConfig
from forgeai.ingest.chunking import Chunk
from forgeai.llm.fake import FakeLLMClient
from forgeai.retrieval.hybrid import HybridRetriever
from forgeai.settings import Settings


def _trace_line(timestamp: float, event: str, message: str) -> str:
    return json.dumps({"timestamp": timestamp, "event": event, "data": {"msg": message}})


def _completed_run(runs_dir, run_id: str) -> None:
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True)
    (run_dir / "agent_final.json").write_text("{}", encoding="utf-8")
    (run_dir / "trace.jsonl").write_text(
        "\n".join(
            [
                _trace_line(1.0, "log", "event one"),
                _trace_line(2.0, "log", "event two"),
                _trace_line(3.0, "log", "event three"),
            ]
        )
        + "\n",
        encoding="utf-8",
    )


@pytest.mark.asyncio
async def test_sse_replays_after_last_event_id(tmp_path, monkeypatch):
    run_id = "run_last_event_id"
    _completed_run(tmp_path, run_id)
    monkeypatch.setattr(
        api_module,
        "get_settings",
        lambda: SimpleNamespace(runs_dir=tmp_path),
    )

    transport = httpx.ASGITransport(app=api_module.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get(
            f"/api/runs/{run_id}/events",
            headers={"Last-Event-ID": "2.0"},
        )

    assert response.status_code == 200
    assert "event one" not in response.text
    assert "event two" not in response.text
    assert "event three" in response.text


@pytest.mark.asyncio
async def test_sse_replays_after_since_query(tmp_path, monkeypatch):
    run_id = "run_since_query"
    _completed_run(tmp_path, run_id)
    monkeypatch.setattr(
        api_module,
        "get_settings",
        lambda: SimpleNamespace(runs_dir=tmp_path),
    )

    transport = httpx.ASGITransport(app=api_module.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get(
            f"/api/runs/{run_id}/events",
            params={"since": 1.5},
        )

    assert response.status_code == 200
    assert "event one" not in response.text
    assert "event two" in response.text
    assert "event three" in response.text


class _StubChatRunner:
    async def chat(self, message: str) -> Any:
        contract = SimpleNamespace(
            answer=f"Saved reply to: {message}",
            citations=[],
            tool_calls_made=[],
            refusal_flag=False,
        )
        return SimpleNamespace(contract=contract)

    def reset(self) -> None:
        pass


@pytest.fixture
def api_client(tmp_path, monkeypatch):
    monkeypatch.setattr(
        api_module,
        "get_settings",
        lambda: SimpleNamespace(runs_dir=tmp_path),
    )
    run_id = "run_chat_persistence"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    (run_dir / "agent_final.json").write_text("{}", encoding="utf-8")
    monkeypatch.setitem(api_module._CHAT_RUNNERS, f"{run_id}:session-crud", _StubChatRunner())
    monkeypatch.setitem(api_module._CHAT_RUNNERS, f"{run_id}:session-restart", _StubChatRunner())
    return tmp_path, run_id


@pytest.mark.asyncio
async def test_chat_session_create_list_get_delete(api_client):
    runs_dir, run_id = api_client
    transport = httpx.ASGITransport(app=api_module.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            f"/api/runs/{run_id}/chat",
            json={"message": "first question", "session_id": "session-crud"},
        )
        assert response.status_code == 200
        assert "Saved reply to: first question" in response.text

        sessions = await client.get(f"/api/runs/{run_id}/chat")
        assert sessions.status_code == 200
        assert sessions.json()[0]["session_id"] == "session-crud"
        assert sessions.json()[0]["message_count"] == 2

        history = await client.get(f"/api/runs/{run_id}/chat/session-crud")
        assert [message["role"] for message in history.json()["messages"]] == [
            "user",
            "assistant",
        ]

        deleted = await client.delete(f"/api/runs/{run_id}/chat/session-crud")
        assert deleted.json() == {"status": "deleted", "session_id": "session-crud"}
        empty_history = await client.get(f"/api/runs/{run_id}/chat/session-crud")
        assert empty_history.json() == {"session_id": "session-crud", "messages": []}

    assert not (runs_dir / run_id / "chat" / "session-crud.jsonl").exists()


@pytest.mark.asyncio
async def test_chat_session_survives_api_process_restart(api_client):
    runs_dir, run_id = api_client
    transport = httpx.ASGITransport(app=api_module.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            f"/api/runs/{run_id}/chat",
            json={"message": "persist me", "session_id": "session-restart"},
        )
        assert response.status_code == 200

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    env = os.environ.copy()
    env["RUNS_DIR"] = str(runs_dir)
    env["FORGE_ENV"] = "production"
    project_root = Path(__file__).resolve().parents[2]
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "forgeai.api.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        cwd=project_root,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        base_url = f"http://127.0.0.1:{port}"
        ready = False
        for _ in range(150):
            if process.poll() is not None:
                break
            try:
                health = httpx.get(f"{base_url}/api/health", timeout=0.25)
                if health.status_code == 200:
                    ready = True
                    break
            except httpx.HTTPError:
                pass
            time.sleep(0.2)
        if not ready:
            if process.poll() is None:
                process.terminate()
            output, _ = process.communicate(timeout=5)
            pytest.fail(f"Restarted API did not become ready within 30 seconds:\n{output}")

        if process.poll() is not None:
            output, _ = process.communicate()
            pytest.fail(f"Restarted API exited before serving requests:\n{output}")
        async with httpx.AsyncClient(base_url=base_url) as client:
            sessions = await client.get(f"/api/runs/{run_id}/chat")
            history = await client.get(f"/api/runs/{run_id}/chat/session-restart")

        assert sessions.status_code == 200
        assert sessions.json()[0]["session_id"] == "session-restart"
        assert [message["content"] for message in history.json()["messages"]] == [
            "persist me",
            "Saved reply to: persist me",
        ]
    finally:
        process.terminate()
        try:
            process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate(timeout=5)


@pytest.mark.asyncio
async def test_ui_created_run_answers_two_part_chat_question(tmp_path, monkeypatch):
    monkeypatch.setenv("FORGE_ENV", "test")
    leave_text = (
        "Shore staff receive 24 working days of annual leave, "
        "increasing to 27 days after five years."
    )
    application_text = (
        "Employees submit leave applications to their manager at least 14 days in advance."
    )
    retriever = HybridRetriever(
        [
            Chunk("leave#1", "leave_policy.md", leave_text, 0, len(leave_text)),
            Chunk("leave#2", "leave_application.md", application_text, 0, len(application_text)),
        ]
    )
    fake_llm = FakeLLMClient()
    fake_llm.enqueue(
        "Shore staff receive 24 working days, rising to 27 after five years. "
        "Employees apply by submitting a request to their manager at least 14 days in advance."
    )

    class NoOpOrchestrator:
        def __init__(self, **kwargs):
            pass

        def run(self):
            async def no_events():
                if False:
                    yield None

            return no_events()

    settings = Settings(runs_dir=tmp_path)
    monkeypatch.setattr(api_module, "get_settings", lambda: settings)
    monkeypatch.setattr(api_module, "OllamaClient", lambda **kwargs: fake_llm)
    monkeypatch.setattr(api_module, "Orchestrator", NoOpOrchestrator)
    monkeypatch.setattr(
        api_module.HybridRetriever,
        "load",
        classmethod(lambda cls, run_dir: retriever),
    )

    transport = httpx.ASGITransport(app=api_module.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        created = await client.post(
            "/api/runs",
            data={"brief": "Answer HR questions from policy.", "max_rounds": "1"},
            files=[
                ("files", ("leave_policy.md", leave_text.encode(), "text/markdown")),
                ("files", ("leave_application.md", application_text.encode(), "text/markdown")),
            ],
        )
        assert created.status_code == 200
        run_id = created.json()["run_id"]
        run_dir = tmp_path / run_id
        (run_dir / "agent_final.json").write_text(
            AgentDefinition(
                name="HR assistant",
                system_prompt="Answer from HR policy only.",
                retrieval=RetrievalConfig(top_k=2, hybrid_alpha=0.0),
            ).model_dump_json(),
            encoding="utf-8",
        )
        await asyncio.sleep(0)

        response = await client.post(
            f"/api/runs/{run_id}/chat",
            json={
                "message": (
                    "What is the annual leave entitlement for shore staff, "
                    "and how can employees apply for leave?"
                ),
                "session_id": "two-part",
            },
        )
        assert response.status_code == 200
        assert "24 working days" in response.text
        assert "manager" in response.text

        history = await client.get(f"/api/runs/{run_id}/chat/two-part")
        messages = history.json()["messages"]
        assert [message["role"] for message in messages] == ["user", "assistant"]
        assert "24 working days" in messages[1]["content"]
        assert {citation["source_file"] for citation in messages[1]["citations"]} == {
            "leave_policy.md",
            "leave_application.md",
        }

    api_module._CHAT_RUNNERS.pop(run_id, None)
    task = api_module._ACTIVE_TASKS.pop(run_id, None)
    if task is not None:
        await task


@pytest.mark.asyncio
async def test_create_run_rejects_four_optimizer_rounds():
    transport = httpx.ASGITransport(app=api_module.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/runs",
            data={"brief": "A sufficiently long build brief.", "max_rounds": "4"},
        )
    assert response.status_code == 422
    assert "between 1 and 3" in response.json()["detail"]
