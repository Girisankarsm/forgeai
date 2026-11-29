"""FakeLLMClient — deterministic test double for the LLMClient interface.

Usage:
    fake = FakeLLMClient()
    fake.enqueue('{"name": "test"}')   # next complete() returns this content
    fake.enqueue_embed([[0.1, 0.2]])   # next embed() returns this
"""

from __future__ import annotations

import json
from collections import deque
from typing import Any

from pydantic import BaseModel

from forgeai.llm.base import LLMClient, LLMResponse, Message


class FakeLLMClient(LLMClient):
    """Scriptable LLM test double.

    - `enqueue(content)`: add a string response to the FIFO queue.
    - `enqueue_embed(vectors)`: add embedding vectors to the embed queue.
    - If the queue is empty, returns a configurable `default_content`.
    - Records all calls in `calls` for assertion.
    """

    def __init__(self, default_content: str = '{"ok": true}') -> None:
        self._content_queue: deque[str] = deque()
        self._embed_queue: deque[list[list[float]]] = deque()
        self.default_content = default_content
        self.calls: list[dict[str, Any]] = []

    def enqueue(self, content: str) -> None:
        self._content_queue.append(content)

    def enqueue_json(self, obj: Any) -> None:
        self._content_queue.append(json.dumps(obj))

    def enqueue_embed(self, vectors: list[list[float]]) -> None:
        self._embed_queue.append(vectors)

    async def complete(
        self,
        messages: list[Message],
        *,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        timeout: float = 60.0,
        response_format: type[BaseModel] | None = None,
    ) -> LLMResponse:
        content = self._content_queue.popleft() if self._content_queue else self.default_content
        self.calls.append(
            {
                "messages": [m.model_dump() for m in messages],
                "model": model,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "timeout": timeout,
                "response_format": response_format,
                "returned": content,
            }
        )
        return LLMResponse(
            content=content,
            model=model,
            prompt_tokens=len(" ".join(m.content for m in messages).split()),
            completion_tokens=len(content.split()),
            latency_ms=1.0,
        )

    async def embed(
        self,
        texts: list[str],
        *,
        model: str,
        timeout: float = 30.0,
    ) -> list[list[float]]:
        if self._embed_queue:
            return self._embed_queue.popleft()
        dim = 384
        return [[0.0] * dim for _ in texts]
