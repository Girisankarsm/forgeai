"""LLMClient ABC and shared data types."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, Field


class Message(BaseModel):
    """A single message in a conversation."""

    role: str = Field(pattern=r"^(system|user|assistant)$")
    content: str


class LLMResponse(BaseModel):
    """Normalised response from any LLM backend."""

    content: str
    model: str
    provider: str = "unknown"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    load_duration_ms: float | None = None
    inference_duration_ms: float | None = None
    retry_count: int = 0
    raw: dict[str, Any] = Field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class StageFailure(BaseModel):
    """Sentinel returned by structured_call() when all recovery paths fail.

    Stages should handle this gracefully — log it, degrade, never raise.
    """

    stage: str
    reason: str
    raw_content: str = ""
    last_validation_error: str = ""


class LLMClient(ABC):
    """Port (interface) for all LLM access.

    Implementations: OllamaClient, FakeLLMClient, OpenAIClient (future).
    """

    provider: str = "unknown"

    @abstractmethod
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
        """Generate a completion.

        If `response_format` is provided, the implementation SHOULD request
        JSON output constrained to that schema (e.g. Ollama format param).
        """
        ...

    @abstractmethod
    async def embed(
        self,
        texts: list[str],
        *,
        model: str,
        timeout: float = 30.0,
    ) -> list[list[float]]:
        """Return dense embeddings for each text."""
        ...
