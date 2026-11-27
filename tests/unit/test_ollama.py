"""Unit tests for OllamaClient with mocked HTTP calls."""

from unittest.mock import AsyncMock, patch

import httpx
import pytest

from forgeai.llm.base import Message
from forgeai.llm.ollama import OllamaClient


@pytest.mark.asyncio
async def test_ollama_complete_success():
    client = OllamaClient(base_url="http://test:11434")
    mock_resp = httpx.Response(
        200,
        json={
            "message": {"content": "Hello world!"},
            "usage": {"prompt_tokens": 5, "completion_tokens": 2},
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
