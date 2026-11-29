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

import asyncio
import json
import time
from pathlib import Path
from typing import TypeVar

import structlog
from pydantic import BaseModel, ValidationError

from forgeai.llm.base import LLMClient, LLMResponse, Message, StageFailure
from forgeai.llm.budget import BudgetExhausted
from forgeai.llm.tracing import prompt_hash, write_llm_trace
from forgeai.settings import LLMRole

log = structlog.get_logger(__name__)

T = TypeVar("T", bound=BaseModel)

_REPAIR_SYSTEM = (
    Path(__file__).resolve().parents[3] / "prompts" / "structured_json_repair.md"
).read_text(encoding="utf-8")


async def structured_call(
    client: LLMClient,
    messages: list[Message],
    schema: type[T],
    *,
    model: str,
    stage: str = "unknown",
    run_dir: Path | None = None,
    max_retries: int = 2,
    temperature: float = 0.0,
    timeout: float = 60.0,
    max_tokens: int = 2048,
    role: LLMRole = "builder",
) -> T | StageFailure:
    """Call the LLM and return a validated instance of `schema`.

    Returns `StageFailure` (never raises) if all recovery paths fail.
    """
    request_hash = prompt_hash(messages)
    last_error = ""
    last_content = ""

    for attempt in range(max_retries + 1):
        t0 = time.perf_counter()
        try:
            resp: LLMResponse = await client.complete(
                messages,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout,
                response_format=schema,
            )
        except BudgetExhausted:
            raise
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
                latency_ms=(time.perf_counter() - t0) * 1000,
                outcome="cancelled",
                retry_count=attempt,
            )
            raise
        except Exception as exc:
            log.warning(
                "structured_call.network_error",
                stage=stage,
                attempt=attempt,
                error=str(exc),
            )
            write_llm_trace(
                run_dir,
                stage=stage,
                role=role,
                provider=getattr(client, "provider", "unknown"),
                model=model,
                request_hash=request_hash,
                prompt_tokens=0,
                completion_tokens=0,
                latency_ms=(time.perf_counter() - t0) * 1000,
                outcome=f"network_error:{exc!r}",
                retry_count=attempt,
            )
            last_error = str(exc)
            continue

        latency_ms = (time.perf_counter() - t0) * 1000
        last_content = resp.content

        try:
            parsed = schema.model_validate_json(resp.content)
            write_llm_trace(
                run_dir,
                stage=stage,
                role=role,
                provider=getattr(client, "provider", "unknown"),
                model=model,
                request_hash=request_hash,
                prompt_tokens=resp.prompt_tokens,
                completion_tokens=resp.completion_tokens,
                latency_ms=latency_ms,
                outcome="ok",
                retry_count=attempt + resp.retry_count,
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
            write_llm_trace(
                run_dir,
                stage=stage,
                role=role,
                provider=getattr(client, "provider", "unknown"),
                model=model,
                request_hash=request_hash,
                prompt_tokens=resp.prompt_tokens,
                completion_tokens=resp.completion_tokens,
                latency_ms=latency_ms,
                outcome=f"validation_error:{last_error[:80]}",
                retry_count=attempt + resp.retry_count,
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
        repair_resp = await client.complete(
            repair_messages,
            model=model,
            temperature=0.0,
            max_tokens=max_tokens,
            timeout=timeout,
        )
        latency_ms = (time.perf_counter() - t0) * 1000
        repaired = schema.model_validate_json(repair_resp.content)
        write_llm_trace(
            run_dir,
            stage=stage,
            role=role,
            provider=getattr(client, "provider", "unknown"),
            model=model,
            request_hash=prompt_hash(repair_messages),
            prompt_tokens=repair_resp.prompt_tokens,
            completion_tokens=repair_resp.completion_tokens,
            latency_ms=latency_ms,
            outcome="repair_ok",
            retry_count=max_retries + 1,
        )
        log.info("structured_call.repair_ok", stage=stage)
        return repaired
    except BudgetExhausted:
        raise
    except asyncio.CancelledError:
        write_llm_trace(
            run_dir,
            stage=stage,
            role=role,
            provider=getattr(client, "provider", "unknown"),
            model=model,
            request_hash=prompt_hash(repair_messages),
            prompt_tokens=0,
            completion_tokens=0,
            latency_ms=(time.perf_counter() - t0) * 1000,
            outcome="cancelled",
            retry_count=max_retries + 1,
        )
        raise
    except Exception as repair_exc:
        latency_ms = (time.perf_counter() - t0) * 1000
        write_llm_trace(
            run_dir,
            stage=stage,
            role=role,
            provider=getattr(client, "provider", "unknown"),
            model=model,
            request_hash=prompt_hash(repair_messages),
            prompt_tokens=0,
            completion_tokens=0,
            latency_ms=latency_ms,
            outcome=f"repair_failed:{repair_exc!r}",
            retry_count=max_retries + 1,
        )
        log.error(
            "structured_call.repair_failed",
            stage=stage,
            error=str(repair_exc)[:200],
        )

    return StageFailure(
        stage=stage,
        reason="All recovery paths failed",
        raw_content=last_content[:500],
        last_validation_error=last_error[:500],
    )
