"""Agent Generator stage — outputs declarative AgentDefinition."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from forgeai.core.models import (
    AgentDefinition,
    ChunkingConfig,
    GroundabilitySummary,
    Requirements,
    RetrievalConfig,
    ToolRef,
)
from forgeai.ingest.loaders import LoadedDocument
from forgeai.llm.base import Message, StageFailure
from forgeai.llm.structured import structured_call
from forgeai.settings import Settings
from forgeai.tools.registry import ToolRegistry, get_default_tool_registry
from forgeai.tools.validator import infer_required_tool_names, validate_tool_selection

if TYPE_CHECKING:
    from forgeai.llm.base import LLMClient

log = logging.getLogger(__name__)


class AgentGeneratorLLMOutput(BaseModel):
    name: str
    system_prompt: str
    chunk_size: int = Field(default=512, ge=64, le=4096)
    chunk_overlap: int = Field(default=64, ge=0, le=512)
    top_k: int = Field(default=5, ge=1, le=50)
    hybrid_alpha: float = Field(default=0.5, ge=0.0, le=1.0)
    min_score: float = Field(default=0.0, ge=0.0, le=1.0)
    proposed_tools: list[ToolRef]
    refusal_policy: str


@dataclass
class GeneratorInput:
    requirements: Requirements
    groundability: GroundabilitySummary
    documents: list[LoadedDocument] = field(default_factory=list)
    registry: ToolRegistry | None = None
    iteration: int = 0


DEFAULT_OUTPUT_CONTRACT = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "properties": {
        "answer": {"type": "string", "description": "The generated answer or refusal message"},
        "citations": {
            "type": "array",
            "items": {"$ref": "#/$defs/CitationRef"},
            "description": "Evidence chunks supporting facts in the answer",
        },
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "refusal_flag": {"type": "boolean", "description": "True if the question was refused"},
        "tool_calls_made": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Names of tools executed to formulate this answer",
        },
    },
    "required": ["answer", "citations", "confidence", "refusal_flag", "tool_calls_made"],
}


class AgentGeneratorStage:
    name = "generator"
    version = "1.0.0"

    async def run(
        self,
        input: GeneratorInput,
        *,
        run_dir: Path,
        client: LLMClient,
        settings: Settings,
    ) -> AgentDefinition:
        out_file = run_dir / f"agent_v{input.iteration}.json"
        if out_file.exists():
            try:
                data = json.loads(out_file.read_text())
                return AgentDefinition.model_validate(data)
            except (OSError, ValueError, TypeError) as exc:
                log.warning("Cached agent definition is invalid and will be regenerated: %s", exc)

        registry = input.registry or get_default_tool_registry()
        required_tool_names = infer_required_tool_names(input.requirements, input.documents)

        # Format prompt
        prompt_template = (Path("prompts") / "agent_generator.md").read_text()
        prompt_content = (
            prompt_template.replace("{{ scope }}", input.requirements.scope)
            .replace("{{ audience }}", input.requirements.audience)
            .replace("{{ tone }}", input.requirements.tone)
            .replace(
                "{{ must_answer_topics }}",
                "\n".join(f"- {t}" for t in input.requirements.must_answer_topics),
            )
            .replace(
                "{{ must_refuse_topics }}",
                "\n".join(f"- {t}" for t in input.requirements.must_refuse_topics),
            )
            .replace(
                "{{ groundability_findings }}",
                f"Blocked: {input.groundability.blocked}, Warn: {input.groundability.warn}. "
                f"Total topics: {len(input.groundability.topics)}",
            )
            .replace(
                "{{ available_tools }}",
                json.dumps([t.to_json_schema() for t in registry.list_tools()], indent=2),
            )
            .replace(
                "{{ required_tools }}",
                "\n".join(f"- {name}" for name in required_tool_names) or "- None",
            )
        )

        system_prompt = (Path("prompts") / "agent_generator_system.md").read_text()
        messages = [
            Message(role="system", content=system_prompt),
            Message(role="user", content=prompt_content),
        ]

        role_config = settings.role_config("builder")
        llm_out = await structured_call(
            client=client,
            messages=messages,
            schema=AgentGeneratorLLMOutput,
            model=role_config.model,
            stage=self.name,
            run_dir=run_dir,
            max_retries=settings.max_retries,
            temperature=role_config.temperature,
            timeout=role_config.timeout,
            role="builder",
        )

        if isinstance(llm_out, StageFailure):
            raise RuntimeError(
                f"Agent generation failed: {llm_out.last_validation_error or llm_out.reason}"
            )
        parsed = llm_out

        # Validate model proposals, then enforce the exact tool set derived from
        # the requirements and document manifest.
        val_result = validate_tool_selection(
            brief=input.requirements.scope,
            requirements=input.requirements,
            proposed_tools=parsed.proposed_tools,
            registry=registry,
            documents=input.documents,
        )

        generation_rationale: dict[str, str] = {}
        required_names = set(required_tool_names)
        accepted_proposals: dict[str, ToolRef] = {}
        rejected_reasons: dict[str, str] = {}
        for proposed in parsed.proposed_tools:
            if proposed.name not in required_names:
                rejected_reasons[proposed.name] = (
                    f"Tool '{proposed.name}' was not selected from the requirements "
                    "and document manifest."
                )
            elif proposed in val_result.accepted:
                accepted_proposals.setdefault(proposed.name, proposed)

        fallback_justifications = {
            "csv_lookup": "Look up required records in the attached CSV document.",
            "calculator": "Calculate required totals using supported prices and quantities.",
            "http_api": "Fetch the live weather data requested by the requirements.",
            "current_date": "Resolve the current date or relative deadline requested.",
        }
        reference_terms = {
            "csv_lookup": (
                "lookup",
                "look up",
                "catalog",
                "inventory",
                "availability",
                "stock",
                "part",
                "sku",
                "lead time",
                "minimum order",
            ),
            "calculator": (
                "total",
                "quantity",
                "unit price",
                "freight",
                "arithmetic",
                "calculate",
                "calculation",
                "price",
                "cost",
            ),
            "http_api": ("weather", "forecast", "temperature", "rain", "wind"),
            "current_date": (
                "today",
                "current date",
                "current time",
                "deadline",
                "expiry",
                "days until",
            ),
        }
        accepted_tools: list[ToolRef] = []
        for name in required_tool_names:
            if registry.get(name) is None:
                raise RuntimeError(f"Required tool '{name}' is not registered.")
            reference = next(
                (
                    topic
                    for topic in input.requirements.must_answer_topics
                    if any(term in topic.casefold() for term in reference_terms[name])
                ),
                input.requirements.scope,
            )
            candidate = accepted_proposals.get(name) or ToolRef(
                name=name,
                justification=fallback_justifications[name],
                requirement_ref=reference,
            )
            checked = validate_tool_selection(
                brief=input.requirements.scope,
                requirements=input.requirements,
                proposed_tools=[candidate],
                registry=registry,
                documents=input.documents,
            )
            if not checked.accepted:
                reason = (
                    checked.rejected[0].reason
                    if checked.rejected
                    else "Tool validation returned no accepted result."
                )
                raise RuntimeError(f"Required tool '{name}' failed validation: {reason}")
            accepted = checked.accepted[0]
            accepted_tools.append(accepted)
            generation_rationale[name] = accepted.justification

        for name, reason in rejected_reasons.items():
            generation_rationale[name] = f"REJECTED: {reason}"

        if {tool.name for tool in accepted_tools} != required_names:
            raise RuntimeError("Generated tool selection does not match the required tool set.")

        # Construct AgentDefinition
        agent_def = AgentDefinition(
            schema_version="1.0",
            name=parsed.name,
            created_at=datetime.now(UTC),
            iteration=input.iteration,
            system_prompt=parsed.system_prompt,
            chunking=ChunkingConfig(size=parsed.chunk_size, overlap=parsed.chunk_overlap),
            retrieval=RetrievalConfig(
                top_k=parsed.top_k,
                hybrid_alpha=parsed.hybrid_alpha,
                min_score=min(parsed.min_score, 0.35),
            ),
            tools=accepted_tools,
            output_contract_schema=DEFAULT_OUTPUT_CONTRACT,
            refusal_policy=parsed.refusal_policy,
            generation_rationale=generation_rationale,
            groundability_summary=input.groundability,
        )

        # Persist to run_dir
        run_dir.mkdir(parents=True, exist_ok=True)
        out_file.write_text(agent_def.model_dump_json(indent=2))

        return agent_def
