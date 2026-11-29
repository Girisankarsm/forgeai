from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from forgeai.api import main as api_main
from forgeai.llm.fake import FakeLLMClient
from forgeai.settings import Settings


def _questions(count: int) -> dict[str, object]:
    return {
        "questions": [
            {
                "id": f"q{index}",
                "question": f"Clarify topic {index}?",
                "why": f"Topic {index} is unclear.",
                "default": f"Default {index}",
            }
            for index in range(1, count + 1)
        ]
    }


class _NoopOrchestrator:
    instances: list[_NoopOrchestrator] = []

    def __init__(self, *args, **kwargs):
        self.review_requirements = kwargs.get("review_requirements")
        self.instances.append(self)

    async def run(self):
        yield SimpleNamespace(
            event="run_finished",
            data={"status": "completed"},
            timestamp=time.time(),
        )


def test_intake_endpoints_and_existing_auto_start(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("FORGE_ENV", "test")
    settings = Settings(runs_dir=tmp_path)
    monkeypatch.setattr(api_main, "get_settings", lambda: settings)
    _NoopOrchestrator.instances.clear()

    question_llm = FakeLLMClient()
    question_llm.enqueue_json(_questions(8))
    answer_llm = FakeLLMClient()
    answer_llm.enqueue_json(
        {
            "scope": "A staff policy assistant.",
            "audience": "Staff",
            "tone": "Clear",
            "must_answer_topics": ["Staff policies"],
            "must_refuse_topics": [],
        }
    )
    pipeline_llm = FakeLLMClient()
    auto_llm = FakeLLMClient()
    llm_clients = iter([question_llm, answer_llm, pipeline_llm, auto_llm])
    monkeypatch.setattr(api_main, "_create_llm_client", lambda _settings: next(llm_clients))
    monkeypatch.setattr(api_main, "Orchestrator", _NoopOrchestrator)

    with TestClient(api_main.app) as client:
        question_response = client.post(
            "/api/intake/questions",
            data={
                "brief": "An assistant for staff policies.",
                "builder_model": "llama3.2:3b",
                "judge_model": "qwen2.5:3b",
                "budget_tokens": "75000",
                "max_rounds": "1",
                "review_requirements": "true",
            },
            files=[("files", ("policy.txt", b"# Policy\nPolicy content.", "text/plain"))],
        )
        assert question_response.status_code == 200
        response_data = question_response.json()
        assert len(response_data["questions"]) == 5
        run_id = response_data["run_id"]
        run_dir = tmp_path / run_id
        run_config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
        assert run_config["builder_model"] == "llama3.2:3b"
        assert run_config["judge_model"] == "qwen2.5:3b"
        assert run_config["chat_model"] == "llama3.2:3b"
        assert run_config["budget_tokens"] == 75000
        assert run_config["max_rounds"] == 1
        assert run_config["review_requirements"] is True
        state = json.loads((run_dir / "run_state.json").read_text(encoding="utf-8"))
        assert state["current_stage"] == "intake_waiting"
        assert client.get(f"/api/runs/{run_id}/intake").status_code == 200

        answer_response = client.post(
            "/api/intake/answers",
            json={
                "run_id": run_id,
                "answers": {"q1": "A user-provided answer."},
                "skipped": False,
            },
        )
        assert answer_response.status_code == 200
        assert answer_response.json()["status"] == "running"
        dialogue = json.loads((run_dir / "intake_dialogue.json").read_text(encoding="utf-8"))
        assert dialogue["source"] == "user"
        assert dialogue["answers"]["q1"] == "A user-provided answer."
        assert (run_dir / "requirements.json").is_file()
        assert _NoopOrchestrator.instances[-1].review_requirements is True
        assert client.get(f"/api/runs/{run_id}/intake").status_code == 409

        auto_response = client.post(
            "/api/runs",
            data={"brief": "An unattended assistant for policy questions."},
        )
        assert auto_response.status_code == 200
        assert auto_response.json()["status"] == "running"
