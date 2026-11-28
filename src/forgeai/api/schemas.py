"""API schemas for HTTP and SSE communication."""

from __future__ import annotations

from pydantic import BaseModel, Field

from forgeai.settings import get_settings


class BuildRequest(BaseModel):
    brief: str = Field(..., min_length=10, description="One-paragraph agent brief")
    builder_model: str = Field(default_factory=lambda: get_settings().default_model)
    judge_model: str = Field(default_factory=lambda: get_settings().judge_model)
    budget_tokens: int = Field(default_factory=lambda: get_settings().default_token_budget, ge=1000)
    max_rounds: int = Field(
        default_factory=lambda: get_settings().max_optimizer_iterations, ge=1, le=3
    )
    review_requirements: bool = Field(default=False)


class BuildResponse(BaseModel):
    run_id: str
    status: str
    message: str
    stream_url: str


class StageProgressEvent(BaseModel):
    stage_id: str
    stage_name: str
    status: str  # "pending" | "running" | "done" | "failed" | "skipped"
    details: str = ""
    timestamp: float


class LogEvent(BaseModel):
    id: str
    level: str  # "info" | "warn" | "error" | "debug"
    text: str
    timestamp: float


class MeterEvent(BaseModel):
    tokens_used: int
    tokens_budget: int
    latency_ms: float
    cost_estimate_usd: float = 0.0


class AlertEvent(BaseModel):
    level: str  # "warn" | "error" | "info"
    title: str
    message: str
