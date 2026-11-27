"""Unit tests for GroundabilityGuardStage."""

from pathlib import Path

import pytest

from forgeai.core.models import CoverageStatus, Requirements
from forgeai.ingest.chunking import Chunk
from forgeai.llm.fake import FakeLLMClient
from forgeai.retrieval.hybrid import HybridRetriever
from forgeai.settings import Settings
from forgeai.stages.groundability import GroundabilityGuardStage, GroundabilityInput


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
        must_answer_topics=["vacation days", "crypto investment advice"],  # Crypto is unsupported!
        must_refuse_topics=["legal liability"],
    )

    # Model responses for entailment checks:
    # 1. vacation days -> SUPPORTED
    fake_llm.enqueue_json({"status": "SUPPORTED", "rationale": "Directly covered in handbook."})
    # Note: "crypto investment advice" will have low score and be marked UNSUPPORTED automatically

    inp = GroundabilityInput(requirements=req, retriever=retriever)
    out = await stage.run(inp, run_dir=tmp_path, client=fake_llm, settings=settings)

    # 1. Check summary
    assert len(out.summary.topics) == 2
    crypto_cov = next(t for t in out.summary.topics if "crypto" in t.topic)
    assert crypto_cov.status == CoverageStatus.UNSUPPORTED

    vacation_cov = next(t for t in out.summary.topics if "vacation" in t.topic)
    assert vacation_cov.status == CoverageStatus.SUPPORTED

    # 2. Check that unsupported topic was moved to must_refuse_topics
    assert "crypto investment advice" not in out.updated_requirements.must_answer_topics
    assert any("crypto investment advice" in r for r in out.updated_requirements.must_refuse_topics)
    assert out.summary.warn

    # 3. Check persistence
    assert (tmp_path / "groundability.json").exists()
