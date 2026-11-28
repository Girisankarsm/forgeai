"""Opt-in real Ollama inference smoke test; never substitutes a fake client."""

import os

import pytest

from forgeai.llm.base import Message
from forgeai.llm.ollama import OllamaClient
from forgeai.settings import Settings


@pytest.mark.asyncio
@pytest.mark.skipif(
    os.environ.get("FORGE_REAL_MODEL_SMOKE") != "1",
    reason="Set FORGE_REAL_MODEL_SMOKE=1 to call the configured local Ollama model.",
)
async def test_real_ollama_returns_a_completion():
    settings = Settings()
    client = OllamaClient(
        base_url=settings.ollama_base_url,
        max_retries=0,
        timeout=120.0,
    )
    try:
        response = await client.complete(
            [Message(role="user", content="Reply briefly with a local model health check.")],
            model=settings.default_model,
            temperature=0.0,
            max_tokens=32,
        )
    finally:
        await client.aclose()

    assert response.model == settings.default_model
    assert response.content.strip()
    assert response.latency_ms > 0
    print(
        f"Real Ollama smoke passed: model={response.model}, "
        f"tokens={response.total_tokens}, latency_ms={response.latency_ms:.1f}, "
        f"response={response.content.strip()!r}"
    )
