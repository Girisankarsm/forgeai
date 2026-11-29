"""Run-level token budget enforcement for completion calls."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from forgeai.llm.base import LLMClient, LLMResponse, Message

log = logging.getLogger(__name__)


class BudgetExhausted(RuntimeError):
    """Raised before a completion call when the run has consumed its token budget."""

    def __init__(self, tokens_used: int, budget_tokens: int) -> None:
        self.tokens_used = tokens_used
        self.budget_tokens = budget_tokens
        super().__init__(
            f"Token budget exhausted ({tokens_used} tokens used of {budget_tokens})."
        )


class BudgetedLLMClient(LLMClient):
    """Serialize and account for all completion calls belonging to one run."""

    def __init__(self, client: LLMClient, budget_tokens: int, run_dir: Path) -> None:
        if budget_tokens < 1:
            raise ValueError("budget_tokens must be positive.")
        self._client = client
        self.provider = getattr(client, "provider", "unknown")
        self.budget_tokens = budget_tokens
        self._usage_path = run_dir / "budget_usage.json"
        self._lock = asyncio.Lock()
        self.prompt_tokens, self.completion_tokens = self._load_usage(run_dir)
        self._persist_usage()

    @property
    def tokens_used(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def _load_usage(self, run_dir: Path) -> tuple[int, int]:
        if self._usage_path.exists():
            try:
                data = json.loads(self._usage_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise RuntimeError(f"Could not read token usage for {run_dir.name}.") from exc
            prompt_tokens = data.get("prompt_tokens", 0)
            completion_tokens = data.get("completion_tokens", 0)
            if (
                not isinstance(prompt_tokens, int)
                or isinstance(prompt_tokens, bool)
                or prompt_tokens < 0
                or not isinstance(completion_tokens, int)
                or isinstance(completion_tokens, bool)
                or completion_tokens < 0
            ):
                raise ValueError(f"Token usage for {run_dir.name} is invalid.")
            return prompt_tokens, completion_tokens

        trace_path = run_dir / "trace.jsonl"
        prompt_tokens = 0
        completion_tokens = 0
        if trace_path.exists():
            for line_number, line in enumerate(
                trace_path.read_text(encoding="utf-8").splitlines(), start=1
            ):
                try:
                    entry: Any = json.loads(line)
                except json.JSONDecodeError:
                    log.warning("Ignoring invalid trace JSON at %s:%d", trace_path, line_number)
                    continue
                if not isinstance(entry, dict):
                    continue
                prompt = entry.get("prompt_tokens", 0)
                completion = entry.get("completion_tokens", 0)
                if (
                    isinstance(prompt, int)
                    and not isinstance(prompt, bool)
                    and prompt >= 0
                    and isinstance(completion, int)
                    and not isinstance(completion, bool)
                    and completion >= 0
                ):
                    prompt_tokens += prompt
                    completion_tokens += completion
        return prompt_tokens, completion_tokens

    def _persist_usage(self) -> None:
        self._usage_path.parent.mkdir(parents=True, exist_ok=True)
        self._usage_path.write_text(
            json.dumps(
                {
                    "prompt_tokens": self.prompt_tokens,
                    "completion_tokens": self.completion_tokens,
                    "tokens_used": self.tokens_used,
                    "budget_tokens": self.budget_tokens,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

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
        async with self._lock:
            remaining = self.budget_tokens - self.tokens_used
            if remaining <= 0:
                raise BudgetExhausted(self.tokens_used, self.budget_tokens)
            response = await self._client.complete(
                messages,
                model=model,
                temperature=temperature,
                max_tokens=min(max_tokens, remaining),
                timeout=timeout,
                response_format=response_format,
            )
            self.prompt_tokens += max(0, response.prompt_tokens)
            self.completion_tokens += max(0, response.completion_tokens)
            self._persist_usage()
            return response

    async def embed(
        self,
        texts: list[str],
        *,
        model: str,
        timeout: float = 30.0,
    ) -> list[list[float]]:
        return await self._client.embed(texts, model=model, timeout=timeout)
