"""Agent Generator stage — outputs declarative AgentDefinition."""

from __future__ import annotations

import json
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
from forgeai.tools.validator import validate_tool_selection

if TYPE_CHECKING:
    from forgeai.llm.base import LLMClient


class AgentGeneratorLLMOutput(BaseModel):
    name: str = "Assistant"
    system_prompt: str
    chunk_size: int = Field(default=512, ge=64, le=4096)
    chunk_overlap: int = Field(default=64, ge=0, le=512)
    top_k: int = Field(default=5, ge=1, le=50)
    hybrid_alpha: float = Field(default=0.5, ge=0.0, le=1.0)
    min_score: float = Field(default=0.0, ge=0.0, le=1.0)
    proposed_tools: list[ToolRef] = Field(default_factory=list)
    refusal_policy: str = "Refuse any request not grounded in the source documentation."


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
            except Exception:
                pass

        registry = input.registry or get_default_tool_registry()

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
        )

        messages = [
            Message(
                role="system",
                content=(
                    "You are the Agent Generator. Construct a declarative, robust, and safe "
                    "AgentDefinition."
                ),
            ),
            Message(role="user", content=prompt_content),
        ]

        llm_out = await structured_call(
            client=client,
            messages=messages,
            schema=AgentGeneratorLLMOutput,
            model=settings.default_model,
            stage=self.name,
            run_dir=run_dir,
            max_retries=settings.max_retries,
            fallback=AgentGeneratorLLMOutput(
                name="ForgeAssistant",
                system_prompt=(
                    f"You are an assistant for {input.requirements.scope}. "
                    f"Audience: {input.requirements.audience}. Tone: {input.requirements.tone}. "
                    "Base answers on retrieved evidence. Refuse unsupported questions."
                ),
                proposed_tools=[],
                refusal_policy="Refuse requests outside scope or unsupported by documentation.",
            ),
        )

        parsed = (
            llm_out
            if not isinstance(llm_out, StageFailure)
            else AgentGeneratorLLMOutput(
                name="ForgeAssistant",
                system_prompt=f"You are an assistant for {input.requirements.scope}.",
            )
        )

        # Two-step tool validation: Reject ungrounded tools deterministically
        val_result = validate_tool_selection(
            brief=input.requirements.scope,
            requirements=input.requirements,
            proposed_tools=parsed.proposed_tools,
            registry=registry,
            documents=input.documents,
        )

        accepted_tools = val_result.accepted
        generation_rationale: dict[str, str] = {}
        for t in accepted_tools:
            generation_rationale[t.name] = t.justification
        for rej in val_result.rejected:
            generation_rationale[rej.tool_ref.name] = f"REJECTED: {rej.reason}"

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
                min_score=parsed.min_score,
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
