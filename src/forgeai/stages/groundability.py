"""Groundability Guard stage — cross-examines brief topics against evidence."""

from __future__ import annotations

import asyncio
import json
import logging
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
from forgeai.core.topic_filter import (
    filter_document_topics,
    filter_requirement_topics,
    is_meta_topic,
)
from forgeai.llm.base import Message, StageFailure
from forgeai.llm.structured import structured_call
from forgeai.settings import Settings

if TYPE_CHECKING:
    from forgeai.llm.base import LLMClient
    from forgeai.retrieval.hybrid import HybridRetriever

log = logging.getLogger(__name__)


class EntailmentCheckOutput(BaseModel):
    status: CoverageStatus
    rationale: str = Field(default="")


@dataclass
class GroundabilityInput:
    requirements: Requirements
    retriever: HybridRetriever


@dataclass
class GroundabilityOutput:
    summary: GroundabilitySummary
    updated_requirements: Requirements


def _apply_unsupported_topics(
    requirements: Requirements, unsupported_topics: list[str]
) -> Requirements:
    requirements = filter_requirement_topics(requirements)
    unsupported = filter_document_topics(unsupported_topics)
    new_must_answer = [
        topic for topic in requirements.must_answer_topics if topic not in unsupported
    ]
    new_must_refuse = list(requirements.must_refuse_topics)
    for topic in unsupported:
        if topic not in new_must_refuse:
            new_must_refuse.append(topic)

    open_risks = list(requirements.open_risks)
    if unsupported:
        risk = f"Unsupported requested topics: {', '.join(unsupported)}"
        if risk not in open_risks:
            open_risks.append(risk)

    return Requirements(
        scope=requirements.scope,
        audience=requirements.audience,
        tone=requirements.tone,
        must_answer_topics=new_must_answer,
        must_refuse_topics=new_must_refuse,
        assumptions=requirements.assumptions,
        open_risks=open_risks,
    )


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
        requirements = filter_requirement_topics(input.requirements)

        # Check cache
        cache_file = run_dir / "groundability.json"
        if cache_file.exists():
            try:
                data = json.loads(cache_file.read_text())
                cached_summary = GroundabilitySummary.model_validate(data)
                cached_topics = [
                    topic for topic in cached_summary.topics if not is_meta_topic(topic.topic)
                ]
                unsupported = [
                    topic.topic
                    for topic in cached_topics
                    if topic.status == CoverageStatus.UNSUPPORTED
                ]
                n_unsupported = len(unsupported)
                summary = GroundabilitySummary(
                    topics=cached_topics,
                    blocked=bool(cached_topics) and n_unsupported == len(cached_topics),
                    warn=n_unsupported > 0,
                )
                return GroundabilityOutput(
                    summary=summary,
                    updated_requirements=_apply_unsupported_topics(requirements, unsupported),
                )
            except (OSError, ValueError, TypeError) as exc:
                log.warning("Cached groundability data is invalid and will be regenerated: %s", exc)

        topics = filter_document_topics(
            [*requirements.must_answer_topics, *requirements.must_refuse_topics]
        )
        coverages: list[TopicCoverage] = []
        unsupported_topics: list[str] = []

        prompt_template = (Path("prompts") / "groundability_check.md").read_text()
        system_prompt = (Path("prompts") / "groundability_system.md").read_text()
        semaphore = asyncio.Semaphore(settings.model_call_concurrency)

        async def assess_topic(topic: str) -> TopicCoverage | StageFailure:
            # 1. Retrieve top chunks for topic
            async with semaphore:
                results = await input.retriever.retrieve(
                    query=topic,
                    client=client,
                    top_k=3,
                    hybrid_alpha=0.5,
                )

                if not results or results[0].score < 0.15:
                    return TopicCoverage(
                        topic=topic,
                        status=CoverageStatus.UNSUPPORTED,
                        retrieval_score=results[0].score if results else 0.0,
                        evidence=[],
                        rationale="No relevant text retrieved from repository documents.",
                    )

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
                    Message(role="system", content=system_prompt),
                    Message(role="user", content=prompt),
                ]

                role_config = settings.role_config("builder")
                entailment = await structured_call(
                    client=client,
                    messages=messages,
                    schema=EntailmentCheckOutput,
                    model=role_config.model,
                    stage=self.name,
                    run_dir=run_dir,
                    max_retries=settings.max_retries,
                    max_tokens=256,
                    temperature=role_config.temperature,
                    timeout=role_config.timeout,
                    role="builder",
                )

            if isinstance(entailment, StageFailure):
                return entailment
            return TopicCoverage(
                topic=topic,
                status=entailment.status,
                retrieval_score=round(top_score, 3),
                evidence=citations,
                rationale=entailment.rationale,
            )

        results = await asyncio.gather(*(assess_topic(topic) for topic in topics))
        coverages = []
        unsupported_topics = []
        for topic, result in zip(topics, results, strict=True):
            if isinstance(result, StageFailure):
                raise RuntimeError(
                    f"Groundability check failed for '{topic}': "
                    f"{result.last_validation_error or result.reason}"
                )
            coverages.append(result)
            if result.status == CoverageStatus.UNSUPPORTED:
                unsupported_topics.append(topic)

        n_unsupported = len(unsupported_topics)
        total_topics = len(topics)
        blocked = n_unsupported > 0 and (total_topics > 0 and n_unsupported == total_topics)
        warn = n_unsupported > 0

        summary = GroundabilitySummary(
            topics=coverages,
            blocked=blocked,
            warn=warn,
        )

        updated_reqs = _apply_unsupported_topics(requirements, unsupported_topics)

        # Persist summary
        run_dir.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(summary.model_dump_json(indent=2))

        return GroundabilityOutput(
            summary=summary,
            updated_requirements=updated_reqs,
        )
