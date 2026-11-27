"""Integration tests for FastAPI endpoints and SSE streaming."""

import httpx
import pytest
from api.main import app


@pytest.mark.asyncio
async def test_api_start_build_and_get():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Start build with form data
        resp = await client.post(
            "/api/builds",
            data={
                "brief": "A helpful assistant for customer questions regarding returns.",
                "builder_model": "llama3.1:8b",
                "judge_model": "qwen2.5:7b",
                "budget_tokens": "30000",
                "max_rounds": "2",
            },
            files={"files": ("sample.txt", b"Returns must be initiated within 30 days.")},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "run_id" in data
        assert data["status"] == "running"
        run_id = data["run_id"]

        # Fetch run details
        run_resp = await client.get(f"/api/runs/{run_id}")
        assert run_resp.status_code == 200
        run_data = run_resp.json()
        assert run_data["run_id"] == run_id
        assert "sample.txt" in run_data["files"]


@pytest.mark.asyncio
async def test_api_stream_sse_events():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Start a build
        start_resp = await client.post(
            "/api/builds",
            data={"brief": "Internal IT helpdesk bot for password and access requests."},
        )
        run_id = start_resp.json()["run_id"]

        # Stream events
        async with client.stream("GET", f"/api/builds/{run_id}/stream") as stream_resp:
            assert stream_resp.status_code == 200
            events_received = []
            async for line in stream_resp.aiter_lines():
                if line.startswith("event:"):
                    events_received.append(line.split(":", 1)[1].strip())
                if len(events_received) >= 4 or "complete" in events_received:
                    break

            assert len(events_received) > 0
            assert any(e in events_received for e in ("stage", "log", "meter"))
