"""Unit tests for OllamaClient with mocked HTTP calls."""

from unittest.mock import AsyncMock, patch

import httpx
import pytest

from forgeai.llm import ollama as ollama_module
from forgeai.llm.base import Message
from forgeai.llm.ollama import OllamaClient
from forgeai.settings import Settings


@pytest.mark.asyncio
async def test_ollama_complete_success():
    client = OllamaClient(base_url="http://test:11434")
    mock_resp = httpx.Response(
        200,
        json={
            "message": {"content": "Hello world!"},
            "usage": {"prompt_tokens": 5, "completion_tokens": 2},
            "load_duration": 12_500_000,
            "prompt_eval_duration": 3_000_000,
            "eval_duration": 6_000_000,
        },
        request=httpx.Request("POST", "http://test:11434/api/chat"),
    )
    with patch.object(client._http, "post", new_callable=AsyncMock) as mock_post:
        mock_post.return_value = mock_resp
        res = await client.complete(
            [Message(role="user", content="hi")],
            model="llama3.1:8b",
        )
        assert res.content == "Hello world!"
        assert res.model == "llama3.1:8b"
        assert res.prompt_tokens == 5
        assert res.completion_tokens == 2
        assert res.load_duration_ms == 12.5
        assert res.inference_duration_ms == 9.0
    await client.aclose()


@pytest.mark.asyncio
async def test_ollama_embed_success():
    client = OllamaClient(base_url="http://test:11434")
    mock_resp = httpx.Response(
        200,
        json={"embedding": [0.1, 0.2, 0.3]},
        request=httpx.Request("POST", "http://test:11434/api/embeddings"),
    )
    with patch.object(client._http, "post", new_callable=AsyncMock) as mock_post:
        mock_post.return_value = mock_resp
        vecs = await client.embed(["test doc"], model="nomic-embed-text")
        assert len(vecs) == 1
        assert vecs[0] == [0.1, 0.2, 0.3]
    await client.aclose()


@pytest.mark.asyncio
async def test_ollama_complete_sends_keep_alive_and_context(monkeypatch):
    settings = Settings(ollama_keep_alive="20m", ollama_num_ctx=2048)
    monkeypatch.setattr("forgeai.llm.ollama.get_settings", lambda: settings)
    client = OllamaClient(base_url="http://test:11434")
    mock_resp = httpx.Response(
        200,
        json={"message": {"content": "ok"}},
        request=httpx.Request("POST", "http://test:11434/api/chat"),
    )
    with patch.object(client._http, "post", new_callable=AsyncMock) as mock_post:
        mock_post.return_value = mock_resp
        await client.complete([Message(role="user", content="hi")], model="llama3.2:3b")

    payload = mock_post.await_args.kwargs["json"]
    assert payload["keep_alive"] == "20m"
    assert payload["options"]["num_ctx"] == 2048
    await client.aclose()


def test_ollama_connect_error_uses_thirty_second_retry_wait():
    assert ollama_module._retry_wait_seconds(1, httpx.ConnectError("unavailable")) == 30.0
    assert ollama_module._retry_wait_seconds(1, httpx.ReadTimeout("slow")) == 1.0


@pytest.mark.asyncio
async def test_ollama_retries_connect_error_three_times(monkeypatch):
    client = OllamaClient(base_url="http://test:11434", max_retries=5)
    monkeypatch.setattr(ollama_module, "_retry_wait_seconds", lambda *_args: 0.0)
    with patch.object(client._http, "post", new_callable=AsyncMock) as mock_post:
        mock_post.side_effect = httpx.ConnectError("unavailable")

        with pytest.raises(httpx.ConnectError, match="unavailable"):
            await client.complete([Message(role="user", content="hi")], model="test")

        assert mock_post.await_count == 3
    await client.aclose()
