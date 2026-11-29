"""Adapter for OpenAI-compatible chat-completion and embedding endpoints."""

from __future__ import annotations

import time
from typing import Any
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from forgeai.llm.base import LLMClient, LLMResponse, Message
from forgeai.settings import get_settings


class OpenAICompatibleClient(LLMClient):
    """Uses the OpenAI API wire format without persisting credentials."""

    provider = "openai_compatible"

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> None:
        settings = get_settings()
        selected_url = (base_url or settings.openai_compatible_base_url).rstrip("/") + "/"
        parsed_url = urlparse(selected_url)
        if (
            not parsed_url.scheme
            or not parsed_url.netloc
            or parsed_url.username
            or parsed_url.password
        ):
            raise ValueError(
                "OPENAI_COMPATIBLE_BASE_URL must be an HTTP(S) URL without credentials."
            )
        selected_key = api_key or (
            settings.openai_compatible_api_key.get_secret_value()
            if settings.openai_compatible_api_key is not None
            else ""
        )
        if not selected_key:
            raise ValueError(
                "OPENAI_COMPATIBLE_API_KEY is required for the OpenAI-compatible provider."
            )
        self._max_retries = max_retries if max_retries is not None else settings.max_retries
        self._default_timeout = timeout if timeout is not None else settings.request_timeout
        self._http = httpx.AsyncClient(
            base_url=selected_url,
            timeout=self._default_timeout,
            headers={
                "Authorization": f"Bearer {selected_key}",
                "Content-Type": "application/json",
            },
        )

    async def complete(
        self,
        messages: list[Message],
        *,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        timeout: float | None = None,
        response_format: type[BaseModel] | None = None,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": model,
            "messages": [message.model_dump() for message in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format is not None:
            payload["response_format"] = {"type": "json_object"}

        started = time.perf_counter()
        attempt_count = 0
        async for attempt in AsyncRetrying(
            retry=retry_if_exception_type((httpx.TimeoutException, httpx.NetworkError)),
            stop=stop_after_attempt(self._max_retries + 1),
            wait=wait_exponential(multiplier=1, min=1, max=10),
            reraise=True,
        ):
            with attempt:
                attempt_count = attempt.retry_state.attempt_number
                response = await self._http.post(
                    "chat/completions",
                    json=payload,
                    timeout=timeout or self._default_timeout,
                )
                response.raise_for_status()

        data = response.json()
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise ValueError("OpenAI-compatible chat response has no choices.")
        message = choices[0].get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            raise ValueError("OpenAI-compatible chat response has no text content.")
        usage = data.get("usage")
        usage = usage if isinstance(usage, dict) else {}
        return LLMResponse(
            content=content,
            model=model,
            provider=self.provider,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            latency_ms=(time.perf_counter() - started) * 1000,
            retry_count=max(0, attempt_count - 1),
            raw=data,
        )

    async def embed(
        self,
        texts: list[str],
        *,
        model: str,
        timeout: float = 30.0,
    ) -> list[list[float]]:
        response = await self._http.post(
            "embeddings",
            json={"model": model, "input": texts},
            timeout=timeout,
        )
        response.raise_for_status()
        data = response.json().get("data")
        if not isinstance(data, list):
            raise ValueError("OpenAI-compatible embedding response has no data array.")
        ordered: list[tuple[int, list[float]]] = []
        for item in data:
            if not isinstance(item, dict) or not isinstance(item.get("embedding"), list):
                raise ValueError("OpenAI-compatible embedding response contains invalid data.")
            index = item.get("index")
            ordered.append(
                (
                    int(index) if isinstance(index, int) else len(ordered),
                    item["embedding"],
                )
            )
        ordered.sort(key=lambda pair: pair[0])
        embeddings = [vector for _, vector in ordered]
        if len(embeddings) != len(texts):
            raise ValueError("OpenAI-compatible endpoint returned an unexpected embedding count.")
        return embeddings

    async def aclose(self) -> None:
        await self._http.aclose()
