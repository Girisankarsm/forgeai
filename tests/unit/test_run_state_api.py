import json
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from forgeai.api.main import app
from forgeai.settings import Settings, get_settings


@pytest.fixture
def client():
    get_settings.cache_clear()
    yield TestClient(app)
    get_settings.cache_clear()


def test_public_build_config_uses_central_settings(client: TestClient, monkeypatch):
    monkeypatch.setenv("DEFAULT_MODEL", "builder-custom:1")
    monkeypatch.setenv("JUDGE_MODEL", "judge-custom:1")
    monkeypatch.setenv("AVAILABLE_MODELS", '["builder-custom:1","judge-custom:1"]')
    monkeypatch.setenv("DEFAULT_TOKEN_BUDGET", "150000")
    monkeypatch.setenv("MAX_OPTIMIZER_ITERATIONS", "2")

    response = client.get("/api/config")

    assert response.status_code == 200
    assert response.json() == {
        "builder_model": "builder-custom:1",
        "judge_model": "judge-custom:1",
        "available_models": ["builder-custom:1", "judge-custom:1"],
        "budget_tokens": 150000,
        "max_rounds": 2,
    }


def test_archive_uses_persisted_status_instead_of_stage_inference(
    client: TestClient, tmp_path: Path, monkeypatch
):
    from forgeai.api import main as api_main

    run_id = "run_cancelled_archive"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    (run_dir / "run_state.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "status": "cancelled",
                "stages": [{"name": "intake", "status": "done"}],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(api_main, "get_settings", lambda: Settings(runs_dir=tmp_path))

    response = client.get("/api/runs")

    assert response.status_code == 200
    assert response.json()[0]["status"] == "cancelled"


def test_failed_run_state_contract(client: TestClient, tmp_path: Path, monkeypatch):
    monkeypatch.setenv("FORGE_ENV", "test")
    # Point _run_path to tmp_path
    run_id = "test_run_failed_123"
    run_dir = tmp_path / run_id
    run_dir.mkdir(parents=True)

    state = {
        "run_id": run_id,
        "status": "failed",
        "failed_stage": "eval_generator",
        "failed_reason_code": "stage_failed",
        "failed_reason": "Eval quality gates were not met: 16 valid cases.",
        "blocked": True,
        "stages": [
            {"name": "intake", "status": "done", "error": None},
            {"name": "groundability", "status": "done", "error": None},
            {"name": "generator", "status": "done", "error": None},
            {
                "name": "eval_generator",
                "status": "failed",
                "error": "Eval quality gates were not met: 16 valid cases.",
            },
            {"name": "optimizer", "status": "pending", "error": None},
        ],
    }
    (run_dir / "run_state.json").write_text(json.dumps(state), encoding="utf-8")
    (run_dir / "agent_v0.json").write_text(
        json.dumps({"name": "HR Policy Agent"}), encoding="utf-8"
    )

    from forgeai.api import main as api_main

    monkeypatch.setattr(
        api_main, "_run_path", lambda rid: run_dir if rid == run_id else tmp_path / rid
    )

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
        "status": "completed_with_warnings",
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

    monkeypatch.setattr(
        api_main, "_run_path", lambda rid: run_dir if rid == run_id else tmp_path / rid
    )

    res = client.get(f"/api/runs/{run_id}")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "completed_with_warnings"


def test_degraded_stage_reason_is_returned(client: TestClient, tmp_path: Path, monkeypatch):
    run_id = "test_run_degraded_stage"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    (run_dir / "run_state.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "status": "completed_with_warnings",
                "stages": [
                    {
                        "name": "eval_generator",
                        "status": "degraded",
                        "degradation_reason": "eval set undersized: 18 valid of 20 required",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    from forgeai.api import main as api_main

    monkeypatch.setattr(api_main, "_run_path", lambda _: run_dir)

    response = client.get(f"/api/runs/{run_id}")

    assert response.status_code == 200
    assert response.json()["stages"][0]["status"] == "degraded"
    assert (
        response.json()["stages"][0]["degradation_reason"]
        == "eval set undersized: 18 valid of 20 required"
    )


def test_completed_run_state(client: TestClient, tmp_path: Path, monkeypatch):
    monkeypatch.setenv("FORGE_ENV", "test")
    run_id = "test_run_done_789"
    run_dir = tmp_path / run_id
    run_dir.mkdir(parents=True)

    state = {
        "run_id": run_id,
        "status": "completed",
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

    monkeypatch.setattr(
        api_main, "_run_path", lambda rid: run_dir if rid == run_id else tmp_path / rid
    )

    res = client.get(f"/api/runs/{run_id}")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "completed"


def test_run_state_returns_persisted_budget_and_intake_metadata(
    client: TestClient, tmp_path: Path, monkeypatch
):
    from forgeai.api import main as api_main

    run_id = "test_run_config_metadata"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    (run_dir / "run_state.json").write_text(
        json.dumps({"run_id": run_id, "status": "running", "stages": []}),
        encoding="utf-8",
    )
    (run_dir / "run_config.json").write_text(
        json.dumps(
            {
                "budget_tokens": 75000,
                "max_rounds": 1,
                "review_requirements": False,
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "intake_dialogue.json").write_text(
        json.dumps(
            {
                "source": "auto_default",
                "questions": [
                    {"id": "q1", "question": "Question one?"},
                    {"id": "q2", "question": "Question two?"},
                ],
                "answers": {"q1": "Answer one.", "q2": "Answer two."},
            }
        ),
        encoding="utf-8",
    )
    settings = Settings(runs_dir=tmp_path)
    monkeypatch.setattr(api_main, "get_settings", lambda: settings)

    response = client.get(f"/api/runs/{run_id}")

    assert response.status_code == 200
    data = response.json()
    assert data["budget_tokens"] == 75000
    assert data["max_rounds"] == 1
    assert data["review_requirements"] is False
    assert data["intake_source"] == "auto_default"
    assert data["intake_question_count"] == 2
    assert data["intake_questions"] == [
        {"id": "q1", "question": "Question one?"},
        {"id": "q2", "question": "Question two?"},
    ]
    assert data["intake_answers"] == {"q1": "Answer one.", "q2": "Answer two."}


def test_run_state_exposes_budget_exhaustion_details(
    client: TestClient, tmp_path: Path, monkeypatch
):
    run_id = "test_run_budget_exhausted"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    (run_dir / "run_state.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "status": "completed_with_warnings",
                "budget_tokens": 1000,
                "budget_exhausted": True,
                "budget_exhausted_stage": "generator",
                "completion_reason": "budget_exhausted",
                "total_prompt_tokens": 700,
                "total_completion_tokens": 300,
                "stages": [],
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "run_config.json").write_text(
        json.dumps({"budget_tokens": 1000}),
        encoding="utf-8",
    )
    from forgeai.api import main as api_main

    monkeypatch.setattr(api_main, "_run_path", lambda _: run_dir)
    monkeypatch.setattr(api_main, "get_settings", lambda: Settings(runs_dir=tmp_path))

    response = client.get(f"/api/runs/{run_id}")

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "completed_with_warnings"
    assert data["budget_exhausted"] is True
    assert data["budget_exhausted_stage"] == "generator"
    assert data["completion_reason"] == "budget_exhausted"
    assert data["tokens_used"] == 1000


def test_scorecard_maps_historical_optimizer_category(
    client: TestClient, tmp_path: Path, monkeypatch
):
    run_id = "test_historical_category"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    (run_dir / "scorecard.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "final_score": 0.588,
                "iterations": [
                    {
                        "n_cases": 17,
                        "n_passed": 10,
                        "score_mean": 0.588,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "judge_report.json").write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "case_id": "case-014",
                        "passed": False,
                        "failure_category": "other",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "evalset.json").write_text(
        json.dumps({"cases": [{"id": "case-014", "case_type": "answerable"}]}),
        encoding="utf-8",
    )
    (run_dir / "optimizer_changelog.json").write_text(
        json.dumps(
            [
                {
                    "iteration": 1,
                    "patches": [
                        {
                            "op": "add_prompt_rule",
                            "targets_failure_ids": ["case-014"],
                        }
                    ],
                    "per_category_failures": {"hallucination": 1},
                    "failure_ids_addressed": ["case-014"],
                    "kept": False,
                }
            ]
        ),
        encoding="utf-8",
    )

    from forgeai.api import main as api_main

    monkeypatch.setattr(api_main, "_run_path", lambda _: run_dir)

    response = client.get(f"/api/runs/{run_id}/scorecard")

    assert response.status_code == 200
    assert response.json()["case_results"][0]["failure_category"] == "hallucination"


def test_scorecard_includes_eval_generation_warning(
    client: TestClient, tmp_path: Path, monkeypatch
):
    run_id = "test_run_scorecard_eval_warning"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    (run_dir / "scorecard.json").write_text(
        json.dumps({"run_id": run_id, "iterations": [], "final_score": 0.0}),
        encoding="utf-8",
    )
    warning = "edge 1/6, two_document 0/3, ambiguous 0/2"
    (run_dir / "eval_stats.json").write_text(
        json.dumps({"warning": warning}),
        encoding="utf-8",
    )

    from forgeai.api import main as api_main

    monkeypatch.setattr(api_main, "_run_path", lambda _: run_dir)

    response = client.get(f"/api/runs/{run_id}/scorecard")

    assert response.status_code == 200
    assert response.json()["eval_stats"]["warning"] == warning


def test_scorecard_api_exposes_pass_rate_as_primary_score(
    client: TestClient, tmp_path: Path, monkeypatch
):
    run_id = "test_run_scorecard_pass_rate"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    (run_dir / "scorecard.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "final_score": 0.93,
                "iterations": [
                    {
                        "n_cases": 10,
                        "n_passed": 5,
                        "score_mean": 0.93,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    from forgeai.api import main as api_main

    monkeypatch.setattr(api_main, "_run_path", lambda _: run_dir)

    response = client.get(f"/api/runs/{run_id}/scorecard")

    assert response.status_code == 200
    assert response.json()["final_score"] == 0.5
    assert response.json()["final_mean_score"] == 0.93


def test_cancel_run_persists_terminal_status(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id = "test_run_cancelled_101"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    (run_dir / "run_state.json").write_text(
        json.dumps({"run_id": run_id, "status": "running", "stages": []}),
        encoding="utf-8",
    )
    from forgeai.api import main as api_main

    monkeypatch.setattr(
        api_main, "_run_path", lambda rid: run_dir if rid == run_id else tmp_path / rid
    )

    response = client.post(f"/api/runs/{run_id}/cancel")

    assert response.status_code == 200
    persisted = json.loads((run_dir / "run_state.json").read_text(encoding="utf-8"))
    assert persisted["status"] == "cancelled"
    assert persisted["cancelled"] is True
    assert persisted["failed_reason_code"] == "user_cancelled"
    assert client.get(f"/api/runs/{run_id}").json()["status"] == "cancelled"
