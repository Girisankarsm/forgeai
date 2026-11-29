from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

import forgeai.settings as settings_module
from forgeai.api.main import app as api_app
from forgeai.cli.main import app
from forgeai.core.pipeline import PIPELINE_STAGES, render_pipeline_mermaid
from forgeai.llm.base import Message
from forgeai.llm.fake import FakeLLMClient
from forgeai.llm.tracing import traced_complete, traced_embed
from forgeai.orchestrator.orchestrator import Orchestrator
from forgeai.settings import Settings, get_settings

ROOT = Path(__file__).resolve().parents[2]


def test_orchestrator_order_and_architecture_diagram_use_stage_table():
    assert [stage.name for stage in PIPELINE_STAGES] == Orchestrator.STAGE_ORDER
    document = (ROOT / "docs" / "ARCHITECTURE.md").read_text(encoding="utf-8")
    start_marker = "<!-- GENERATED PIPELINE GRAPH:START -->"
    end_marker = "<!-- GENERATED PIPELINE GRAPH:END -->"
    generated_section = document.split(start_marker, 1)[1].split(end_marker, 1)[0].strip()
    assert generated_section == f"```mermaid\n{render_pipeline_mermaid()}\n```"


def test_get_settings_returns_cached_instance():
    get_settings.cache_clear()
    try:
        assert get_settings() is get_settings()
    finally:
        get_settings.cache_clear()


def test_stage_input_hash_includes_the_models_used_by_that_stage(tmp_path):
    run_dir = tmp_path / "run"
    first = Orchestrator(
        run_dir=run_dir,
        llm=FakeLLMClient(),
        settings=Settings(
            runs_dir=tmp_path,
            default_model="builder:1",
            judge_model="judge:1",
            chat_model="chat:1",
        ),
    )
    second = Orchestrator(
        run_dir=run_dir,
        llm=FakeLLMClient(),
        settings=Settings(
            runs_dir=tmp_path,
            default_model="builder:1",
            judge_model="judge:2",
            chat_model="chat:1",
        ),
    )

    assert first._compute_input_hash("optimizer") != second._compute_input_hash("optimizer")


def test_invalid_settings_have_clear_error(monkeypatch):
    get_settings.cache_clear()
    monkeypatch.setenv("BUILDER_TIMEOUT_SECONDS", "0")
    try:
        with pytest.raises(RuntimeError, match="Invalid ForgeAI configuration"):
            get_settings()
    finally:
        get_settings.cache_clear()


def test_unparseable_settings_have_clear_error(monkeypatch):
    get_settings.cache_clear()
    monkeypatch.setenv("API_PORT", "not-a-port")
    try:
        with pytest.raises(RuntimeError, match="Invalid ForgeAI configuration"):
            get_settings()
    finally:
        get_settings.cache_clear()


def test_invalid_settings_fail_api_startup_with_clear_error(monkeypatch):
    get_settings.cache_clear()
    monkeypatch.setenv("BUILDER_TIMEOUT_SECONDS", "0")
    try:
        with (
            pytest.raises(RuntimeError, match="Invalid ForgeAI configuration"),
            TestClient(api_app),
        ):
            pass
    finally:
        get_settings.cache_clear()


def test_production_guard_import_does_not_load_fake_or_test_modules():
    env = os.environ.copy()
    env["FORGE_ENV"] = "production"
    env["PYTHONPATH"] = str(ROOT / "src")
    script = (
        "import sys; import forgeai.llm.guard; "
        "assert 'forgeai.llm.fake' not in sys.modules; "
        "assert not any(name == 'tests' or name.startswith('tests.') for name in sys.modules)"
    )
    subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )


@pytest.mark.asyncio
async def test_all_model_roles_and_embedding_calls_are_traced(tmp_path):
    client = FakeLLMClient()
    await traced_complete(
        client,
        [Message(role="user", content="build")],
        model="builder:1",
        temperature=0.4,
        timeout=12.0,
        stage="test",
        role="critic",
        run_dir=tmp_path,
    )
    await traced_embed(
        client,
        ["document text"],
        model="embed:1",
        timeout=8.0,
        stage="test",
        run_dir=tmp_path,
    )

    calls = [json.loads(line) for line in (tmp_path / "trace.jsonl").read_text().splitlines()]
    assert [call["role"] for call in calls] == ["critic", "embed"]
    assert all(call["prompt_hash"] for call in calls)
    assert all(call["retry_count"] == 0 for call in calls)
    assert all("load_duration_ms" in call for call in calls)
    assert all("inference_duration_ms" in call for call in calls)
    assert client.calls[0]["temperature"] == 0.4
    assert client.calls[0]["timeout"] == 12.0


def test_doctor_reports_reachable_models_storage_and_free_port(tmp_path, monkeypatch):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        api_port = sock.getsockname()[1]
    settings = Settings(runs_dir=tmp_path, api_port=api_port)
    monkeypatch.setattr(settings_module, "get_settings", lambda: settings)
    import httpx

    roles = ("builder", "critic", "optimizer", "judge", "chat", "embed")
    models = sorted(
        {
            model if ":" in model else f"{model}:latest"
            for model in (settings.role_config(role).model for role in roles)
        }
    )
    monkeypatch.setattr(
        httpx,
        "get",
        lambda *_args, **_kwargs: SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"models": [{"name": name} for name in models]},
        ),
    )

    result = CliRunner().invoke(app, ["doctor"])

    assert result.exit_code == 0, result.output
    assert "PASS Ollama reachable" in result.output
    assert "PASS Required Ollama models" in result.output
    assert "PASS Run directory writable" in result.output
    assert "PASS API port available" in result.output


def test_doctor_fails_when_a_required_model_is_missing(tmp_path, monkeypatch):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        api_port = sock.getsockname()[1]
    settings = Settings(runs_dir=tmp_path, api_port=api_port)
    monkeypatch.setattr(settings_module, "get_settings", lambda: settings)
    import httpx

    monkeypatch.setattr(
        httpx,
        "get",
        lambda *_args, **_kwargs: SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"models": []},
        ),
    )

    result = CliRunner().invoke(app, ["doctor"])

    assert result.exit_code == 1
    assert "FAIL Required Ollama models" in result.output
