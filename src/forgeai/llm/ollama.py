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
    RetryCallState,
    retry_if_exception_type,
)

from forgeai.llm.base import LLMClient, LLMResponse, Message
from forgeai.settings import get_settings

log = structlog.get_logger(__name__)


def _schema_for(model_cls: type[BaseModel]) -> dict[str, Any]:
    """Return JSON schema dict for a Pydantic model."""
    return model_cls.model_json_schema()


def _nanoseconds_to_milliseconds(duration: Any) -> float | None:
    if isinstance(duration, bool) or not isinstance(duration, (int, float)) or duration < 0:
        return None
    return float(duration) / 1_000_000


def _retry_wait_seconds(attempt_number: int, error: BaseException | None) -> float:
    if isinstance(error, httpx.ConnectError):
        return 30.0
    return min(10.0, float(2 ** (attempt_number - 1)))


class OllamaClient(LLMClient):
    """Adapter for Ollama's /api/chat and /api/embeddings endpoints."""

    provider = "ollama"

    def __init__(
        self,
        base_url: str | None = None,
        max_retries: int | None = None,
        timeout: float | None = None,
    ) -> None:
        settings = get_settings()
        self._base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self._keep_alive = settings.ollama_keep_alive
        self._num_ctx = settings.ollama_num_ctx
        self._max_retries = max_retries if max_retries is not None else settings.max_retries
        self._default_timeout = timeout if timeout is not None else settings.request_timeout
        self._http = httpx.AsyncClient(
            base_url=self._base_url,
            timeout=self._default_timeout,
        )

    async def _post_with_retry(
        self, path: str, payload: dict[str, Any], timeout: float
    ) -> tuple[httpx.Response, int]:
        attempt_count = 0

        def wait_for_retry(retry_state: RetryCallState) -> float:
            error = retry_state.outcome.exception() if retry_state.outcome is not None else None
            return _retry_wait_seconds(retry_state.attempt_number, error)

        def stop_after_retry_limit(retry_state: RetryCallState) -> bool:
            error = retry_state.outcome.exception() if retry_state.outcome is not None else None
            attempt_limit = 3 if isinstance(error, httpx.ConnectError) else self._max_retries + 1
            return retry_state.attempt_number >= attempt_limit

        async for attempt in AsyncRetrying(
            retry=retry_if_exception_type((httpx.TimeoutException, httpx.NetworkError)),
            stop=stop_after_retry_limit,
            wait=wait_for_retry,
            reraise=True,
        ):
            with attempt:
                attempt_count = attempt.retry_state.attempt_number
                response = await self._http.post(path, json=payload, timeout=timeout)
                response.raise_for_status()

        return response, attempt_count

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
                "num_ctx": self._num_ctx,
                "seed": 42,
            },
            "keep_alive": self._keep_alive,
            "stream": False,
        }
        if response_format is not None:
            payload["format"] = _schema_for(response_format)

        t0 = time.perf_counter()
        resp, attempt_count = await self._post_with_retry(
            "/api/chat", payload, timeout or self._default_timeout
        )

        latency_ms = (time.perf_counter() - t0) * 1000
        data = resp.json()
        content = data.get("message", {}).get("content", "")
        usage = data.get("usage", {})
        prompt_tokens = data.get("prompt_eval_count") or usage.get("prompt_tokens", 0)
        completion_tokens = data.get("eval_count") or usage.get("completion_tokens", 0)
        load_duration_ms = _nanoseconds_to_milliseconds(data.get("load_duration"))
        prompt_eval_duration_ms = _nanoseconds_to_milliseconds(data.get("prompt_eval_duration"))
        eval_duration_ms = _nanoseconds_to_milliseconds(data.get("eval_duration"))
        inference_duration_ms = (
            prompt_eval_duration_ms + eval_duration_ms
            if prompt_eval_duration_ms is not None and eval_duration_ms is not None
            else None
        )

        log.debug(
            "ollama.complete",
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=round(latency_ms, 1),
            load_duration_ms=load_duration_ms,
            inference_duration_ms=inference_duration_ms,
            prompt_hash=hashlib.sha256(
                json.dumps([m.model_dump() for m in messages]).encode()
            ).hexdigest()[:8],
        )

        return LLMResponse(
            content=content,
            model=model,
            provider=self.provider,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
            load_duration_ms=load_duration_ms,
            inference_duration_ms=inference_duration_ms,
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
        embeddings: list[list[float]] = []
        for text in texts:
            resp, _ = await self._post_with_retry(
                "/api/embeddings",
                {
                    "model": model,
                    "prompt": text,
                    "keep_alive": self._keep_alive,
                },
                timeout,
            )
            embeddings.append(resp.json()["embedding"])
        return embeddings

    async def aclose(self) -> None:
        await self._http.aclose()
