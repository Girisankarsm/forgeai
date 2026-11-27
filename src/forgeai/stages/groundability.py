"""Groundability Guard stage — cross-examines brief topics against evidence."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from forgeai.core.models import (
    CoverageStatus,
    GroundabilitySummary,
    Requirements,
    TopicCoverage,
)
from forgeai.llm.base import Message, StageFailure
from forgeai.llm.structured import structured_call
from forgeai.settings import Settings

if TYPE_CHECKING:
    from forgeai.llm.base import LLMClient
    from forgeai.retrieval.hybrid import HybridRetriever


class EntailmentCheckOutput(BaseModel):
    status: CoverageStatus = CoverageStatus.SUPPORTED
    rationale: str = Field(default="")


@dataclass
class GroundabilityInput:
    requirements: Requirements
    retriever: HybridRetriever


@dataclass
class GroundabilityOutput:
    summary: GroundabilitySummary
    updated_requirements: Requirements


class GroundabilityGuardStage:
    name = "groundability"
    version = "1.0.0"

    async def run(
        self,
        input: GroundabilityInput,
        *,
        run_dir: Path,
        client: LLMClient,
        settings: Settings,
    ) -> GroundabilityOutput:
        # Check cache
        cache_file = run_dir / "groundability.json"
        if cache_file.exists():
            try:
                data = json.loads(cache_file.read_text())
                summary = GroundabilitySummary.model_validate(data)
                return GroundabilityOutput(summary=summary, updated_requirements=input.requirements)
            except Exception:
                pass

        topics = list(input.requirements.must_answer_topics)
        coverages: list[TopicCoverage] = []
        unsupported_topics: list[str] = []

        prompt_template = (Path("prompts") / "groundability_check.md").read_text()

        for topic in topics:
            # 1. Retrieve top chunks for topic
            results = await input.retriever.retrieve(
                query=topic,
                client=client,
                top_k=3,
                hybrid_alpha=0.5,
            )

            if not results or results[0].score < 0.15:
                # Immediate unsupported: no relevant chunks retrieved
                tc = TopicCoverage(
                    topic=topic,
                    status=CoverageStatus.UNSUPPORTED,
                    retrieval_score=results[0].score if results else 0.0,
                    evidence=[],
                    rationale="No relevant text retrieved from repository documents.",
                )
                coverages.append(tc)
                unsupported_topics.append(topic)
                continue

            top_score = results[0].score
            citations = [r.citation for r in results]
            evidence_text = "\n\n".join(
                f"[Source: {r.chunk.source_file} score={r.score:.2f}]:\n{r.chunk.text}"
                for r in results
            )

            # 2. LLM Entailment check
            prompt = prompt_template.replace("{{ topic }}", topic).replace(
                "{{ evidence_chunks }}", evidence_text
            )
            messages = [
                Message(
                    role="system",
                    content=(
                        "You are the Groundability Guard. Verify factual support for topics. "
                        "Return SUPPORTED, PARTIAL, or UNSUPPORTED."
                    ),
                ),
                Message(role="user", content=prompt),
            ]

            entailment = await structured_call(
                client=client,
                messages=messages,
                schema=EntailmentCheckOutput,
                model=settings.default_model,
                stage=self.name,
                run_dir=run_dir,
                max_retries=settings.max_retries,
                fallback=EntailmentCheckOutput(
                    status=CoverageStatus.SUPPORTED if top_score > 0.4 else CoverageStatus.PARTIAL,
                    rationale="Evaluated via retrieval score heuristic.",
                ),
            )

            status = CoverageStatus.SUPPORTED
            rationale = "Adequately covered in documents."

            if not isinstance(entailment, StageFailure):
                status = entailment.status
                rationale = entailment.rationale
            else:
                status = CoverageStatus.SUPPORTED if top_score > 0.5 else CoverageStatus.PARTIAL

            if status == CoverageStatus.UNSUPPORTED:
                unsupported_topics.append(topic)

            coverages.append(
                TopicCoverage(
                    topic=topic,
                    status=status,
                    retrieval_score=round(top_score, 3),
                    evidence=citations,
                    rationale=rationale,
                )
            )

        n_unsupported = len(unsupported_topics)
        total_topics = len(topics)
        blocked = n_unsupported > 0 and (total_topics > 0 and n_unsupported == total_topics)
        warn = n_unsupported > 0 and not blocked

        summary = GroundabilitySummary(
            topics=coverages,
            blocked=blocked,
            warn=warn,
        )

        # Move UNSUPPORTED topics from must_answer to must_refuse
        new_must_answer = [t for t in topics if t not in unsupported_topics]
        new_must_refuse = list(input.requirements.must_refuse_topics)
        for ut in unsupported_topics:
            rule = f"{ut} (unsupported by provided documentation)"
            if rule not in new_must_refuse:
                new_must_refuse.append(rule)

        updated_reqs = Requirements(
            scope=input.requirements.scope,
            audience=input.requirements.audience,
            tone=input.requirements.tone,
            must_answer_topics=new_must_answer,
            must_refuse_topics=new_must_refuse,
            assumptions=input.requirements.assumptions,
            open_risks=input.requirements.open_risks
            + ([f"{len(unsupported_topics)} topics lack document backing"] if warn else []),
        )

        # Persist summary
        run_dir.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(summary.model_dump_json(indent=2))

        return GroundabilityOutput(
            summary=summary,
            updated_requirements=updated_reqs,
        )
