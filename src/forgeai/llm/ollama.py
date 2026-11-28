"""OllamaClient — adapter for the Ollama local inference server."""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any

import httpx
import structlog
from pydantic import BaseModel
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from forgeai.llm.base import LLMClient, LLMResponse, Message
from forgeai.settings import get_settings

log = structlog.get_logger(__name__)


def _schema_for(model_cls: type[BaseModel]) -> dict[str, Any]:
    """Return JSON schema dict for a Pydantic model."""
    return model_cls.model_json_schema()


class OllamaClient(LLMClient):
    """Adapter for Ollama's /api/chat and /api/embeddings endpoints."""

    def __init__(
        self,
        base_url: str | None = None,
        max_retries: int | None = None,
        timeout: float | None = None,
    ) -> None:
        settings = get_settings()
        self._base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self._max_retries = max_retries if max_retries is not None else settings.max_retries
        self._default_timeout = timeout if timeout is not None else settings.request_timeout
        self._http = httpx.AsyncClient(
            base_url=self._base_url,
            timeout=self._default_timeout,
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
            "messages": [m.model_dump() for m in messages],
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "seed": 42,
            },
            "stream": False,
        }
        if response_format is not None:
            payload["format"] = _schema_for(response_format)

        t0 = time.perf_counter()
        async for attempt in AsyncRetrying(
            retry=retry_if_exception_type((httpx.TimeoutException, httpx.NetworkError)),
            stop=stop_after_attempt(self._max_retries + 1),
            wait=wait_exponential(multiplier=1, min=1, max=10),
            reraise=True,
        ):
            with attempt:
                resp = await self._http.post(
                    "/api/chat",
                    json=payload,
                    timeout=timeout or self._default_timeout,
                )
                resp.raise_for_status()

        latency_ms = (time.perf_counter() - t0) * 1000
        data = resp.json()
        content = data.get("message", {}).get("content", "")
        usage = data.get("usage", {})
        prompt_tokens = data.get("prompt_eval_count") or usage.get("prompt_tokens", 0)
        completion_tokens = data.get("eval_count") or usage.get("completion_tokens", 0)

        log.debug(
            "ollama.complete",
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=round(latency_ms, 1),
            prompt_hash=hashlib.sha256(
                json.dumps([m.model_dump() for m in messages]).encode()
            ).hexdigest()[:8],
        )

        return LLMResponse(
            content=content,
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
            raw=data,
        )

    async def embed(
        self,
        texts: list[str],
        *,
        model: str,
        timeout: float = 30.0,
    ) -> list[list[float]]:
        embeddings: list[list[float]] = []
        for text in texts:
            resp = await self._http.post(
                "/api/embeddings",
                json={"model": model, "prompt": text},
                timeout=timeout,
            )
            resp.raise_for_status()
            embeddings.append(resp.json()["embedding"])
        return embeddings

    async def aclose(self) -> None:
        await self._http.aclose()
