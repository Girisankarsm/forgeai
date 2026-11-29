"""Unit tests for GroundabilityGuardStage."""

import asyncio
from pathlib import Path

import pytest

from forgeai.core.models import (
    CoverageStatus,
    GroundabilitySummary,
    Requirements,
    TopicCoverage,
)
from forgeai.ingest.chunking import Chunk
from forgeai.llm.fake import FakeLLMClient
from forgeai.retrieval.hybrid import HybridRetriever, RetrievedChunk
from forgeai.settings import Settings
from forgeai.stages.groundability import GroundabilityGuardStage, GroundabilityInput


@pytest.mark.asyncio
async def test_groundability_propagates_judge_failure_without_heuristic_support(
    tmp_path: Path,
):
    class BrokenLLM(FakeLLMClient):
        async def complete(self, *args, **kwargs):
            raise RuntimeError("model unavailable")

    chunk = Chunk(
        chunk_id="hr#1",
        source_file="handbook.txt",
        text="Employees receive 20 days paid vacation annually.",
        span_start=0,
        span_end=50,
    )

    class StaticRetriever:
        async def retrieve(self, **kwargs):
            return [RetrievedChunk(chunk=chunk, score=0.9)]

    retriever = StaticRetriever()
    requirements = Requirements(
        scope="HR assistant",
        audience="employees",
        tone="helpful",
        must_answer_topics=["Employees receive 20 days paid vacation annually"],
    )

    with pytest.raises(RuntimeError, match="Groundability check failed"):
        await GroundabilityGuardStage().run(
            GroundabilityInput(requirements=requirements, retriever=retriever),
            run_dir=tmp_path,
            client=BrokenLLM(),
            settings=Settings(max_retries=0),
        )

    assert not (tmp_path / "groundability.json").exists()


@pytest.mark.asyncio
async def test_groundability_guard_identifies_unsupported_and_refuses(tmp_path: Path):
    stage = GroundabilityGuardStage()
    fake_llm = FakeLLMClient()
    settings = Settings()

    # Documents only have vacation and medical benefits
    chunks = [
        Chunk(
            chunk_id="hr#1",
            source_file="handbook.txt",
            text="Employees receive 20 days paid vacation annually.",
            span_start=0,
            span_end=50,
        ),
        Chunk(
            chunk_id="hr#2",
            source_file="handbook.txt",
            text="Health insurance covers comprehensive medical and vision.",
            span_start=51,
            span_end=110,
        ),
    ]
    retriever = HybridRetriever(chunks)

    req = Requirements(
        scope="HR assistant",
        audience="employees",
        tone="helpful",
        must_answer_topics=[
            "vacation days",
            "crypto investment advice",
            "out-of-scope inquiries",
            "anything the policies don't cover",
        ],  # Crypto is unsupported!
        must_refuse_topics=["legal liability", "out-of-scope inquiries"],
    )

    # Model responses for entailment checks:
    # 1. vacation days -> SUPPORTED
    fake_llm.enqueue_json({"status": "SUPPORTED", "rationale": "Directly covered in handbook."})
    # Note: "crypto investment advice" will have low score and be marked UNSUPPORTED automatically

    inp = GroundabilityInput(requirements=req, retriever=retriever)
    out = await stage.run(inp, run_dir=tmp_path, client=fake_llm, settings=settings)

    # 1. Check summary
    assert len(out.summary.topics) == 3
    assert all(
        topic.topic not in ("out-of-scope inquiries", "anything the policies don't cover")
        for topic in out.summary.topics
    )
    crypto_cov = next(t for t in out.summary.topics if "crypto" in t.topic)
    assert crypto_cov.status == CoverageStatus.UNSUPPORTED
    legal_cov = next(t for t in out.summary.topics if "legal liability" in t.topic)
    assert legal_cov.status == CoverageStatus.UNSUPPORTED

    vacation_cov = next(t for t in out.summary.topics if "vacation" in t.topic)
    assert vacation_cov.status == CoverageStatus.SUPPORTED

    # 2. Check that unsupported topic was moved to must_refuse_topics
    assert "crypto investment advice" not in out.updated_requirements.must_answer_topics
    assert any("crypto investment advice" in r for r in out.updated_requirements.must_refuse_topics)
    assert out.summary.warn
    assert "out-of-scope inquiries" not in out.updated_requirements.must_refuse_topics

    # 3. Check persistence
    assert (tmp_path / "groundability.json").exists()


@pytest.mark.asyncio
async def test_cached_groundability_reapplies_unsupported_requirements_idempotently(
    tmp_path: Path,
):
    unsupported_topics = ["relocation allowance", "legal advice on dismissals"]
    summary = GroundabilitySummary(
        topics=[
            TopicCoverage(
                topic=topic,
                status=CoverageStatus.UNSUPPORTED,
                retrieval_score=0.0,
            )
            for topic in unsupported_topics
        ],
        warn=True,
    )
    (tmp_path / "groundability.json").write_text(summary.model_dump_json())
    requirements = Requirements(
        scope="HR policy assistant",
        audience="employees",
        tone="professional",
        must_answer_topics=unsupported_topics.copy(),
    )
    stage = GroundabilityGuardStage()

    first = await stage.run(
        GroundabilityInput(requirements=requirements, retriever=HybridRetriever([])),
        run_dir=tmp_path,
        client=FakeLLMClient(),
        settings=Settings(),
    )
    second = await stage.run(
        GroundabilityInput(requirements=first.updated_requirements, retriever=HybridRetriever([])),
        run_dir=tmp_path,
        client=FakeLLMClient(),
        settings=Settings(),
    )

    assert first.updated_requirements.must_answer_topics == []
    assert first.updated_requirements.must_refuse_topics == unsupported_topics
    assert first.updated_requirements.open_risks == [
        "Unsupported requested topics: relocation allowance, legal advice on dismissals"
    ]
    assert second.updated_requirements == first.updated_requirements


@pytest.mark.asyncio
async def test_groundability_bounds_parallel_model_calls(tmp_path: Path):
    class SlowLLM(FakeLLMClient):
        active_calls = 0
        max_active_calls = 0

        async def complete(self, *args, **kwargs):
            self.active_calls += 1
            self.max_active_calls = max(self.max_active_calls, self.active_calls)
            try:
                await asyncio.sleep(0.01)
                return await super().complete(*args, **kwargs)
            finally:
                self.active_calls -= 1

    chunk = Chunk(
        chunk_id="policy#1",
        source_file="policy.txt",
        text="Employees may request leave through the HR portal.",
        span_start=0,
        span_end=50,
    )

    class StaticRetriever:
        async def retrieve(self, **kwargs):
            return [RetrievedChunk(chunk=chunk, score=0.9)]

    client = SlowLLM()
    for _ in range(4):
        client.enqueue_json({"status": "SUPPORTED", "rationale": "Supported by policy."})

    requirements = Requirements(
        scope="HR assistant",
        audience="employees",
        tone="helpful",
        must_answer_topics=["leave", "pay", "benefits", "holidays"],
    )
    output = await GroundabilityGuardStage().run(
        GroundabilityInput(requirements=requirements, retriever=StaticRetriever()),
        run_dir=tmp_path,
        client=client,
        settings=Settings(max_retries=0, model_call_concurrency=2),
    )

    assert client.max_active_calls == 2
    assert [topic.topic for topic in output.summary.topics] == [
        "leave",
        "pay",
        "benefits",
        "holidays",
    ]
