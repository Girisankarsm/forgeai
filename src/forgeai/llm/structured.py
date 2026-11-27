"""structured_call() — the single entry point for structured LLM output.

Safety net layers (in order):
1. Call client.complete(response_format=Schema) — schema-constrained decoding.
2. Parse + validate with Pydantic.
3. On ValidationError: retry up to max_retries, feeding the error back.
4. On persistent failure: attempt a repair prompt.
5. On repair failure: return StageFailure sentinel. NEVER raise.

Every call (success or failure) is written to trace.jsonl.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import TypeVar

import structlog
from pydantic import BaseModel, ValidationError

from forgeai.llm.base import LLMClient, LLMResponse, Message, StageFailure

log = structlog.get_logger(__name__)

T = TypeVar("T", bound=BaseModel)

_REPAIR_SYSTEM = (
    "You are a JSON repair assistant. "
    "Return ONLY valid JSON that conforms to the given schema. "
    "No explanation, no markdown fences."
)


def _write_trace(
    run_dir: Path | None,
    *,
    stage: str,
    model: str,
    prompt_hash: str,
    prompt_tokens: int,
    completion_tokens: int,
    latency_ms: float,
    outcome: str,
    attempt: int,
) -> None:
    if run_dir is None:
        return
    entry = {
        "ts": time.time(),
        "stage": stage,
        "model": model,
        "prompt_hash": prompt_hash,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "latency_ms": round(latency_ms, 1),
        "outcome": outcome,
        "attempt": attempt,
    }
    trace_file = run_dir / "trace.jsonl"
    with trace_file.open("a") as fh:
        fh.write(json.dumps(entry) + "\n")


def _hash_messages(messages: list[Message]) -> str:
    raw = json.dumps([m.model_dump() for m in messages], sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()[:12]


async def structured_call(
    client: LLMClient,
    messages: list[Message],
    schema: type[T],
    *,
    model: str,
    stage: str = "unknown",
    run_dir: Path | None = None,
    max_retries: int = 2,
    fallback: T | None = None,
) -> T | StageFailure:
    """Call the LLM and return a validated instance of `schema`.

    Returns `StageFailure` (never raises) if all recovery paths fail.
    """
    prompt_hash = _hash_messages(messages)
    last_error = ""
    last_content = ""

    for attempt in range(max_retries + 1):
        t0 = time.perf_counter()
        try:
            resp: LLMResponse = await client.complete(
                messages,
                model=model,
                temperature=0.0,
                response_format=schema,
            )
        except Exception as exc:
            log.warning(
                "structured_call.network_error",
                stage=stage,
                attempt=attempt,
                error=str(exc),
            )
            _write_trace(
                run_dir,
                stage=stage,
                model=model,
                prompt_hash=prompt_hash,
                prompt_tokens=0,
                completion_tokens=0,
                latency_ms=(time.perf_counter() - t0) * 1000,
                outcome=f"network_error:{exc!r}",
                attempt=attempt,
            )
            last_error = str(exc)
            continue

        latency_ms = (time.perf_counter() - t0) * 1000
        last_content = resp.content

        try:
            parsed = schema.model_validate_json(resp.content)
            _write_trace(
                run_dir,
                stage=stage,
                model=model,
                prompt_hash=prompt_hash,
                prompt_tokens=resp.prompt_tokens,
                completion_tokens=resp.completion_tokens,
                latency_ms=latency_ms,
                outcome="ok",
                attempt=attempt,
            )
            log.debug(
                "structured_call.ok",
                stage=stage,
                model=model,
                attempt=attempt,
                tokens=resp.total_tokens,
            )
            return parsed

        except (ValidationError, json.JSONDecodeError) as exc:
            last_error = str(exc)
            log.warning(
                "structured_call.validation_error",
                stage=stage,
                attempt=attempt,
                error=last_error[:200],
            )
            _write_trace(
                run_dir,
                stage=stage,
                model=model,
                prompt_hash=prompt_hash,
                prompt_tokens=resp.prompt_tokens,
                completion_tokens=resp.completion_tokens,
                latency_ms=latency_ms,
                outcome=f"validation_error:{last_error[:80]}",
                attempt=attempt,
            )

            if attempt < max_retries:
                # Feed the error back and retry
                messages = messages + [
                    Message(role="assistant", content=resp.content),
                    Message(
                        role="user",
                        content=(
                            f"Your response failed validation:\n{last_error}\n\n"
                            f"Please return ONLY valid JSON matching the schema."
                        ),
                    ),
                ]

    # --- Repair attempt ---
    log.warning("structured_call.attempting_repair", stage=stage)
    schema_str = json.dumps(schema.model_json_schema(), indent=2)
    repair_messages = [
        Message(role="system", content=_REPAIR_SYSTEM),
        Message(
            role="user",
            content=(
                f"Schema:\n{schema_str}\n\n"
                f"Broken JSON:\n{last_content}\n\n"
                f"Validation error:\n{last_error}\n\n"
                f"Return the fixed JSON only."
            ),
        ),
    ]
    t0 = time.perf_counter()
    try:
        repair_resp = await client.complete(repair_messages, model=model, temperature=0.0)
        latency_ms = (time.perf_counter() - t0) * 1000
        repaired = schema.model_validate_json(repair_resp.content)
        _write_trace(
            run_dir,
            stage=stage,
            model=model,
            prompt_hash=prompt_hash,
            prompt_tokens=repair_resp.prompt_tokens,
            completion_tokens=repair_resp.completion_tokens,
            latency_ms=latency_ms,
            outcome="repair_ok",
            attempt=max_retries + 1,
        )
        log.info("structured_call.repair_ok", stage=stage)
        return repaired
    except Exception as repair_exc:
        latency_ms = (time.perf_counter() - t0) * 1000
        _write_trace(
            run_dir,
            stage=stage,
            model=model,
            prompt_hash=prompt_hash,
            prompt_tokens=0,
            completion_tokens=0,
            latency_ms=latency_ms,
            outcome=f"repair_failed:{repair_exc!r}",
            attempt=max_retries + 1,
        )
        log.error(
            "structured_call.repair_failed",
            stage=stage,
            error=str(repair_exc)[:200],
        )

    if fallback is not None:
        log.warning("structured_call.using_fallback", stage=stage)
        return fallback

    return StageFailure(
        stage=stage,
        reason="All recovery paths failed",
        raw_content=last_content[:500],
        last_validation_error=last_error[:500],
    )
