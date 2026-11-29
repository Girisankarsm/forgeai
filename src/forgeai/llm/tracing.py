"""Shared JSONL tracing for model and embedding requests."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from forgeai.llm.base import LLMClient, LLMResponse, Message
from forgeai.settings import LLMRole


def prompt_hash(messages: list[Message] | list[str]) -> str:
    payload: Any
    if not messages or isinstance(messages[0], str):
        payload = messages
    else:
        payload = [message.model_dump() for message in messages if isinstance(message, Message)]
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def write_llm_trace(
    run_dir: Path | None,
    *,
    stage: str,
    role: LLMRole,
    model: str,
    request_hash: str,
    prompt_tokens: int,
    completion_tokens: int,
    latency_ms: float,
    load_duration_ms: float | None = None,
    inference_duration_ms: float | None = None,
    outcome: str,
    provider: str = "unknown",
    retry_count: int = 0,
    extra: dict[str, Any] | None = None,
) -> None:
    if run_dir is None:
        return
    entry: dict[str, Any] = {
        "ts": time.time(),
        "stage": stage,
        "role": role,
        "provider": provider,
        "model": model,
        "prompt_hash": request_hash,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "latency_ms": latency_ms,
        "load_duration_ms": load_duration_ms,
        "inference_duration_ms": inference_duration_ms,
        "outcome": outcome,
        "retry_count": retry_count,
    }
    if extra:
        entry.update(extra)
    with (run_dir / "trace.jsonl").open("a", encoding="utf-8") as trace:
        trace.write(json.dumps(entry) + "\n")


async def traced_complete(
    client: LLMClient,
    messages: list[Message],
    *,
    model: str,
    temperature: float,
    timeout: float,
    stage: str,
    role: LLMRole,
    run_dir: Path | None,
    max_tokens: int = 2048,
    response_format: type[BaseModel] | None = None,
    extra: dict[str, Any] | None = None,
) -> LLMResponse:
    started = time.perf_counter()
    request_hash = prompt_hash(messages)
    try:
        response = await client.complete(
            messages,
            model=model,
            temperature=temperature,
            timeout=timeout,
            max_tokens=max_tokens,
            response_format=response_format,
        )
    except asyncio.CancelledError:
        write_llm_trace(
            run_dir,
            stage=stage,
            role=role,
            provider=getattr(client, "provider", "unknown"),
            model=model,
            request_hash=request_hash,
            prompt_tokens=0,
            completion_tokens=0,
            latency_ms=(time.perf_counter() - started) * 1000,
            outcome="cancelled",
            extra=extra,
        )
        raise
    except Exception as exc:
        write_llm_trace(
            run_dir,
            stage=stage,
            role=role,
            provider=getattr(client, "provider", "unknown"),
            model=model,
            request_hash=request_hash,
            prompt_tokens=0,
            completion_tokens=0,
            latency_ms=(time.perf_counter() - started) * 1000,
            outcome=f"error:{type(exc).__name__}",
            extra=extra,
        )
        raise
    write_llm_trace(
        run_dir,
        stage=stage,
        role=role,
        provider=response.provider,
        model=model,
        request_hash=request_hash,
        prompt_tokens=response.prompt_tokens,
        completion_tokens=response.completion_tokens,
        latency_ms=(time.perf_counter() - started) * 1000,
        load_duration_ms=response.load_duration_ms,
        inference_duration_ms=response.inference_duration_ms,
        outcome="response",
        retry_count=response.retry_count,
        extra=extra,
    )
    return response


async def traced_embed(
    client: LLMClient,
    texts: list[str],
    *,
    model: str,
    timeout: float,
    stage: str,
    run_dir: Path | None,
) -> list[list[float]]:
    started = time.perf_counter()
    request_hash = prompt_hash(texts)
    try:
        embeddings = await client.embed(texts, model=model, timeout=timeout)
    except asyncio.CancelledError:
        write_llm_trace(
            run_dir,
            stage=stage,
            role="embed",
            provider=getattr(client, "provider", "unknown"),
            model=model,
            request_hash=request_hash,
            prompt_tokens=0,
            completion_tokens=0,
            latency_ms=(time.perf_counter() - started) * 1000,
            outcome="cancelled",
        )
        raise
    except Exception as exc:
        write_llm_trace(
            run_dir,
            stage=stage,
            role="embed",
            provider=getattr(client, "provider", "unknown"),
            model=model,
            request_hash=request_hash,
            prompt_tokens=0,
            completion_tokens=0,
            latency_ms=(time.perf_counter() - started) * 1000,
            outcome=f"error:{type(exc).__name__}",
        )
        raise
    write_llm_trace(
        run_dir,
        stage=stage,
        role="embed",
        provider=getattr(client, "provider", "unknown"),
        model=model,
        request_hash=request_hash,
        prompt_tokens=0,
        completion_tokens=0,
        latency_ms=(time.perf_counter() - started) * 1000,
        outcome="response",
    )
    return embeddings
