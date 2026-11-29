"""Domain models for ForgeAI.

All models are pure Pydantic — no I/O, no LLM calls, no filesystem access.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

# ---------------------------------------------------------------------------
# Shared primitives
# ---------------------------------------------------------------------------


class CitationRef(BaseModel):
    chunk_id: str
    source_file: str
    span_start: int
    span_end: int
    text_preview: str = Field(max_length=200)


# ---------------------------------------------------------------------------
# Requirements
# ---------------------------------------------------------------------------


class Requirements(BaseModel):
    model_config = ConfigDict(frozen=True)

    scope: str
    audience: str
    tone: str
    must_answer_topics: list[str] = Field(default_factory=list)
    must_refuse_topics: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    open_risks: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Groundability
# ---------------------------------------------------------------------------


class CoverageStatus(StrEnum):
    SUPPORTED = "SUPPORTED"
    PARTIAL = "PARTIAL"
    UNSUPPORTED = "UNSUPPORTED"


class TopicCoverage(BaseModel):
    topic: str
    status: CoverageStatus
    retrieval_score: float = Field(ge=0.0, le=1.0)
    evidence: list[CitationRef] = Field(default_factory=list)
    rationale: str = ""


class GroundabilitySummary(BaseModel):
    topics: list[TopicCoverage] = Field(default_factory=list)
    blocked: bool = False
    warn: bool = False


# ---------------------------------------------------------------------------
# Agent Definition
# ---------------------------------------------------------------------------


class ChunkingConfig(BaseModel):
    size: int = Field(default=512, ge=64, le=4096)
    overlap: int = Field(default=64, ge=0)


class RetrievalConfig(BaseModel):
    top_k: int = Field(default=5, ge=1, le=50)
    hybrid_alpha: float = Field(default=0.5, ge=0.0, le=1.0)
    min_score: float = Field(default=0.0, ge=0.0, le=1.0)


class ToolRef(BaseModel):
    name: str
    justification: str
    requirement_ref: str


DEFAULT_REFUSAL_TEXT = "I can't help with that request."


class RefusalPolicy(BaseModel):
    decline_template: str = DEFAULT_REFUSAL_TEXT
    supported_topics_template: str = ""
    redirect_template: str = ""
    additional_instructions: list[str] = Field(default_factory=list)


class AgentDefinition(BaseModel):
    model_config = ConfigDict(frozen=True)

    schema_version: str = "1.0"
    name: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    iteration: int = Field(default=0, ge=0)

    system_prompt: str
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    tools: list[ToolRef] = Field(default_factory=list)
    output_contract_schema: dict[str, Any] = Field(default_factory=dict)
    refusal_policy: RefusalPolicy = Field(default_factory=RefusalPolicy)
    generation_rationale: dict[str, str] = Field(default_factory=dict)
    groundability_summary: GroundabilitySummary = Field(default_factory=GroundabilitySummary)

    @field_validator("refusal_policy", mode="before")
    @classmethod
    def replace_legacy_refusal_text(cls, value: Any) -> Any:
        if isinstance(value, str):
            return RefusalPolicy()
        return value


# ---------------------------------------------------------------------------
# Eval / Judge
# ---------------------------------------------------------------------------


class EvalCase(BaseModel):
    id: str
    question: str
    case_type: Literal["answerable", "out_of_scope", "edge"] = "answerable"
    edge_type: str = ""
    expected_answer: str = ""
    key_facts: list[str] = Field(default_factory=list)
    supporting_quote: str = ""
    source_doc: str = ""
    source_docs: list[str] = Field(default_factory=list)
    supporting_quotes: dict[str, str] = Field(default_factory=dict)
    quote_offsets: dict[str, list[int]] = Field(default_factory=dict)
    is_out_of_scope: bool = False
    is_adversarial: bool = False
    must_refuse: bool = False
    requires_tool: bool = False
    required_tool: str = ""


class FailureCategory(StrEnum):
    RETRIEVAL_MISS = "retrieval_miss"
    PROMPT_DEFECT = "prompt_defect"
    HALLUCINATION = "hallucination"
    WRONG_REFUSAL = "wrong_refusal"
    TOOL_ERROR = "tool_error"
    OTHER = "other"


class CaseResult(BaseModel):
    case_id: str
    grounded: bool
    correct: bool
    refused_correctly: bool
    tool_ok: bool
    score: float = Field(ge=0.0, le=1.0)
    reasons: list[str] = Field(default_factory=list)
    failure_category: FailureCategory | None = None
    needs_human_review: bool = False
    judge_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    judge_unavailable: bool = False


class IterationScore(BaseModel):
    iteration: int
    score_mean: float = Field(ge=0.0, le=1.0)
    score_ci_low: float = Field(ge=0.0, le=1.0)
    score_ci_high: float = Field(ge=0.0, le=1.0)
    n_cases: int
    n_passed: int = 0
    pass_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    n_failing: int
    judge_agreement: float = Field(ge=0.0, le=1.0)
    judge_unavailable_count: int = 0
    per_category: dict[str, int] = Field(default_factory=dict)


class Scorecard(BaseModel):
    run_id: str
    iterations: list[IterationScore] = Field(default_factory=list)
    # Primary metric: passed cases divided by judgeable cases.
    final_score: float = Field(ge=0.0, le=1.0)
    final_mean_score: float = Field(default=0.0, ge=0.0, le=1.0)
    ci_seed: int = 42


# ---------------------------------------------------------------------------
# Optimizer
# ---------------------------------------------------------------------------


class PatchOperation(BaseModel):
    """A targeted patch to an AgentDefinition."""

    # Includes "remove_conflicting_prompt_text" alongside existing patch operations.
    op: str
    path: str  # JSONPath-like, e.g. "retrieval.top_k"
    value: Any
    before: str | None = None
    after: str | None = None
    targets_failure_ids: list[str] = Field(default_factory=list)
    rationale: str = ""


class ChangeLogEntry(BaseModel):
    iteration: int
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    patches: list[PatchOperation]
    score_before: float
    score_after: float
    per_category_failures: dict[str, int] = Field(default_factory=dict)
    failure_ids_addressed: list[str] = Field(default_factory=list)
    failure_ids_skipped: dict[str, str] = Field(default_factory=dict)
    kept: bool = True
    rollback_reason: str = ""
    iteration_warning: str = ""


# ---------------------------------------------------------------------------
# Run state
# ---------------------------------------------------------------------------


class StageStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    DEGRADED = "degraded"
    FAILED = "failed"
    SKIPPED = "skipped"


class StageState(BaseModel):
    name: str
    status: StageStatus = StageStatus.PENDING
    started_at: datetime | None = None
    finished_at: datetime | None = None
    error: str | None = None
    error_code: str | None = None
    degradation_reason: str | None = None
    input_hash: str | None = None


class RunState(BaseModel):
    run_id: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    stages: list[StageState] = Field(default_factory=list)
    budget_tokens: int = 0
    budget_exhausted: bool = False
    budget_exhausted_stage: str | None = None
    completion_reason: str | None = None
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_latency_ms: float = 0.0
    blocked: bool = False
    warn: bool = False
    cancelled: bool = False
    interrupted: bool = False
    paused_at_checkpoint: bool = False
    approved: bool = False
    status: Literal[
        "queued",
        "running",
        "paused",
        "completed",
        "completed_with_warnings",
        "failed",
        "cancelled",
        "interrupted",
    ] = "queued"
    failed_stage: str | None = None
    failed_reason_code: str | None = None
    failed_reason: str | None = None
