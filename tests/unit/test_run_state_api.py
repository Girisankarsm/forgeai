import json
from pathlib import Path
from starlette.testclient import TestClient
import pytest
from forgeai.api.main import app


@pytest.fixture
def client():
    return TestClient(app)


def test_failed_run_state_contract(client: TestClient, tmp_path: Path, monkeypatch):
    monkeypatch.setenv("FORGE_ENV", "test")
    # Point _run_path to tmp_path
    run_id = "test_run_failed_123"
    run_dir = tmp_path / run_id
    run_dir.mkdir(parents=True)

    state = {
        "run_id": run_id,
        "blocked": True,
        "stages": [
            {"name": "intake", "status": "done", "error": None},
            {"name": "groundability", "status": "done", "error": None},
            {"name": "generator", "status": "done", "error": None},
            {"name": "eval_generator", "status": "failed", "error": "Eval quality gates were not met: 16 valid cases."},
            {"name": "optimizer", "status": "pending", "error": None},
        ],
    }
    (run_dir / "run_state.json").write_text(json.dumps(state), encoding="utf-8")
    (run_dir / "agent_v0.json").write_text(json.dumps({"name": "HR Policy Agent"}), encoding="utf-8")

    from forgeai.api import main as api_main
    monkeypatch.setattr(api_main, "_run_path", lambda rid: run_dir if rid == run_id else tmp_path / rid)

    res = client.get(f"/api/runs/{run_id}")
    assert res.status_code == 200
    data = res.json()

    assert data["status"] == "failed"
    assert data["failed_stage"] == "eval_generator"
    assert "Eval quality gates" in data["failed_reason"]
    assert data["agent_name"] == "HR Policy Agent"
    assert len(data["stages"]) == 5
    assert data["stages"][3]["status"] == "failed"


def test_completed_with_warnings_run_state(client: TestClient, tmp_path: Path, monkeypatch):
    monkeypatch.setenv("FORGE_ENV", "test")
    run_id = "test_run_warn_456"
    run_dir = tmp_path / run_id
    run_dir.mkdir(parents=True)

    state = {
        "run_id": run_id,
        "blocked": False,
        "warn": True,
        "stages": [
            {"name": "intake", "status": "done", "error": None},
            {"name": "groundability", "status": "done", "error": None},
            {"name": "generator", "status": "done", "error": None},
            {"name": "eval_generator", "status": "done", "error": None},
            {"name": "optimizer", "status": "done", "error": None},
        ],
    }
    (run_dir / "run_state.json").write_text(json.dumps(state), encoding="utf-8")

    from forgeai.api import main as api_main
    monkeypatch.setattr(api_main, "_run_path", lambda rid: run_dir if rid == run_id else tmp_path / rid)

    res = client.get(f"/api/runs/{run_id}")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "completed_with_warnings"


def test_completed_run_state(client: TestClient, tmp_path: Path, monkeypatch):
    monkeypatch.setenv("FORGE_ENV", "test")
    run_id = "test_run_done_789"
    run_dir = tmp_path / run_id
    run_dir.mkdir(parents=True)

    state = {
        "run_id": run_id,
        "blocked": False,
        "warn": False,
        "stages": [
            {"name": "intake", "status": "done", "error": None},
            {"name": "groundability", "status": "done", "error": None},
            {"name": "generator", "status": "done", "error": None},
            {"name": "eval_generator", "status": "done", "error": None},
            {"name": "optimizer", "status": "done", "error": None},
        ],
    }
    (run_dir / "run_state.json").write_text(json.dumps(state), encoding="utf-8")

    from forgeai.api import main as api_main
    monkeypatch.setattr(api_main, "_run_path", lambda rid: run_dir if rid == run_id else tmp_path / rid)

    res = client.get(f"/api/runs/{run_id}")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "completed"
