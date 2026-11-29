"""Tests for the OpenAI-compatible provider and safe traces."""

import json
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from pydantic import BaseModel

from forgeai.llm.base import Message
from forgeai.llm.openai_compatible import OpenAICompatibleClient
from forgeai.llm.tracing import traced_complete, traced_embed


@pytest.mark.asyncio
async def test_openai_compatible_chat_and_embeddings_are_traced_without_key(tmp_path):
    api_key = "private-test-token"
    client = OpenAICompatibleClient(
        base_url="https://models.example/v1",
        api_key=api_key,
    )
    chat_response = httpx.Response(
        200,
        json={
            "choices": [{"message": {"content": "hello"}}],
            "usage": {"prompt_tokens": 4, "completion_tokens": 1},
        },
        request=httpx.Request("POST", "https://models.example/v1/chat/completions"),
    )
    embedding_response = httpx.Response(
        200,
        json={
            "data": [
                {"index": 0, "embedding": [0.1, 0.2]},
            ]
        },
        request=httpx.Request("POST", "https://models.example/v1/embeddings"),
    )
    with patch.object(client._http, "post", new_callable=AsyncMock) as mock_post:
        mock_post.side_effect = [chat_response, embedding_response]
        response = await traced_complete(
            client,
            [Message(role="user", content="hi")],
            model="builder:latest",
            temperature=0.0,
            timeout=10.0,
            stage="generation",
            role="builder",
            run_dir=tmp_path,
        )
        vectors = await traced_embed(
            client,
            ["text"],
            model="embed:latest",
            timeout=10.0,
            stage="retrieval",
            run_dir=tmp_path,
        )

    assert response.content == "hello"
    assert response.provider == "openai_compatible"
    assert response.prompt_tokens == 4
    assert vectors == [[0.1, 0.2]]
    trace = (tmp_path / "trace.jsonl").read_text(encoding="utf-8")
    rows = [json.loads(line) for line in trace.splitlines()]
    assert [(row["role"], row["provider"]) for row in rows] == [
        ("builder", "openai_compatible"),
        ("embed", "openai_compatible"),
    ]
    assert api_key not in trace
    await client.aclose()


@pytest.mark.asyncio
async def test_openai_compatible_sends_json_mode_and_auth_header():
    api_key = "private-test-token"
    client = OpenAICompatibleClient(
        base_url="https://models.example/v1",
        api_key=api_key,
    )
    response = httpx.Response(
        200,
        json={"choices": [{"message": {"content": "{}"}}]},
        request=httpx.Request("POST", "https://models.example/v1/chat/completions"),
    )
    class Payload(BaseModel):
        value: str

    with patch.object(client._http, "post", new_callable=AsyncMock) as mock_post:
        mock_post.return_value = response
        await client.complete(
            [Message(role="user", content="json")],
            model="builder:latest",
            response_format=Payload,
        )
    assert client._http.headers["Authorization"] == f"Bearer {api_key}"
    assert mock_post.await_args.kwargs["json"]["response_format"] == {"type": "json_object"}
    await client.aclose()
