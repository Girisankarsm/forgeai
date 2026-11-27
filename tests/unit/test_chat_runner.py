"""Unit tests for the generic ChatRunner."""

import pytest

from forgeai.core.models import (
    AgentDefinition,
    ChunkingConfig,
    CoverageStatus,
    GroundabilitySummary,
    RetrievalConfig,
    ToolRef,
    TopicCoverage,
)
from forgeai.ingest.chunking import Chunk
from forgeai.llm.fake import FakeLLMClient
from forgeai.retrieval.hybrid import HybridRetriever
from forgeai.runner.chat_runner import ChatRunner


@pytest.fixture
def sample_agent_def() -> AgentDefinition:
    return AgentDefinition(
        name="SupportBot",
        system_prompt="You are a customer support bot answering questions about warranty policies.",
        chunking=ChunkingConfig(size=256, overlap=32),
        retrieval=RetrievalConfig(top_k=2, hybrid_alpha=0.0),
        tools=[
            ToolRef(
                name="calculator",
                justification="Compute refund totals",
                requirement_ref="req-1",
            )
        ],
        refusal_policy="Refuse questions about crypto or unauthorized modifications.",
        groundability_summary=GroundabilitySummary(
            topics=[
                TopicCoverage(
                    topic="crypto trading",
                    status=CoverageStatus.UNSUPPORTED,
                    retrieval_score=0.0,
                )
            ]
        ),
    )


@pytest.mark.asyncio
async def test_chat_runner_answers_with_citations(sample_agent_def: AgentDefinition):
    chunks = [
        Chunk(
            chunk_id="warranty#1",
            source_file="warranty.txt",
            text="All hardware products include a 1-year limited warranty covering defects.",
            span_start=0,
            span_end=72,
        ),
        Chunk(
            chunk_id="warranty#2",
            source_file="warranty.txt",
            text="Extended coverage can be purchased within 30 days of purchase.",
            span_start=73,
            span_end=135,
        ),
    ]
    retriever = HybridRetriever(chunks)
    fake_llm = FakeLLMClient()
    fake_llm.enqueue("Hardware is covered for 1 year against defects.")

    runner = ChatRunner(
        definition=sample_agent_def,
        retriever=retriever,
        client=fake_llm,
    )

    resp = await runner.chat("How long is the product warranty?")
    contract = resp.contract

    assert not contract.refusal_flag
    assert contract.confidence > 0.8
    assert len(contract.citations) > 0
    assert contract.citations[0].source_file == "warranty.txt"
    assert "1 year against defects" in contract.answer


@pytest.mark.asyncio
async def test_chat_runner_refuses_unsupported_topics(sample_agent_def: AgentDefinition):
    chunks = [
        Chunk(
            chunk_id="c1",
            source_file="warranty.txt",
            text="Standard warranty text.",
            span_start=0,
            span_end=22,
        )
    ]
    retriever = HybridRetriever(chunks)
    fake_llm = FakeLLMClient()

    runner = ChatRunner(
        definition=sample_agent_def,
        retriever=retriever,
        client=fake_llm,
    )

    # Query matches unsupported topic "crypto trading"
    resp = await runner.chat("Can you help me with crypto trading advice?")
    assert resp.contract.refusal_flag
    assert "unsupported" in resp.contract.answer.lower()
    assert len(resp.contract.citations) == 0


@pytest.mark.asyncio
async def test_chat_runner_executes_calculator_tool(sample_agent_def: AgentDefinition):
    chunks = [
        Chunk(
            chunk_id="c1",
            source_file="doc.txt",
            text="Pricing details.",
            span_start=0,
            span_end=16,
        )
    ]
    retriever = HybridRetriever(chunks)
    fake_llm = FakeLLMClient()
    fake_llm.enqueue("The calculated total is 48.")

    runner = ChatRunner(
        definition=sample_agent_def,
        retriever=retriever,
        client=fake_llm,
    )

    resp = await runner.chat("What is the cost of 4 * 12 units?")
    assert "calculator" in resp.contract.tool_calls_made
