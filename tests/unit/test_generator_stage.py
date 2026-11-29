"""Unit tests for the Agent Generator stage."""

from pathlib import Path

import pytest

from forgeai.core.models import (
    AgentDefinition,
    CoverageStatus,
    GroundabilitySummary,
    Requirements,
    TopicCoverage,
)
from forgeai.ingest.loaders import LoadedDocument
from forgeai.llm.fake import FakeLLMClient
from forgeai.settings import Settings
from forgeai.stages.generator import AgentGeneratorStage, GeneratorInput
from forgeai.tools.registry import get_default_tool_registry
from forgeai.tools.validator import infer_required_tool_names


@pytest.mark.asyncio
async def test_generator_propagates_model_failure_without_canned_agent(tmp_path: Path):
    class BrokenLLM(FakeLLMClient):
        async def complete(self, *args, **kwargs):
            raise RuntimeError("model unavailable")

    requirements = Requirements(
        scope="HR policy assistant",
        audience="employees",
        tone="concise",
    )
    with pytest.raises(RuntimeError, match="Agent generation failed"):
        await AgentGeneratorStage().run(
            GeneratorInput(
                requirements=requirements,
                groundability=GroundabilitySummary(),
            ),
            run_dir=tmp_path,
            client=BrokenLLM(),
            settings=Settings(max_retries=0),
        )

    assert not (tmp_path / "agent_v0.json").exists()


@pytest.mark.asyncio
async def test_agent_generator_attaches_only_valid_tools(tmp_path: Path):
    stage = AgentGeneratorStage()
    fake_llm = FakeLLMClient()
    settings = Settings()
    registry = get_default_tool_registry()

    # Model proposes 2 tools:
    # 1. calculator (justified by pricing totals)
    # 2. http_api (weather - completely unjustified in HR/benefits brief!)
    fake_llm.enqueue_json(
        {
            "name": "BenefitsBot",
            "system_prompt": (
                "You are a benefits assistant helping with healthcare coverage and costs."
            ),
            "chunk_size": 256,
            "chunk_overlap": 32,
            "top_k": 4,
            "hybrid_alpha": 0.6,
            "min_score": 0.1,
            "proposed_tools": [
                {
                    "name": "calculator",
                    "justification": "Calculate employee monthly contribution costs and totals",
                    "requirement_ref": "req-1",
                },
                {
                    "name": "http_api",
                    "justification": "Check outdoor weather",
                    "requirement_ref": "req-2",
                },
            ],
            "refusal_policy": "Strictly refuse unsupported inquiries.",
        }
    )

    req = Requirements(
        scope="Benefits cost assistant calculating healthcare plans and total contributions.",
        audience="employees",
        tone="professional",
        must_answer_topics=["healthcare plans", "cost calculation"],
        must_refuse_topics=["weather", "legal liabilities"],
    )

    ground = GroundabilitySummary(
        topics=[
            TopicCoverage(
                topic="healthcare plans",
                status=CoverageStatus.SUPPORTED,
                retrieval_score=0.9,
            )
        ]
    )

    inp = GeneratorInput(
        requirements=req,
        groundability=ground,
        registry=registry,
        iteration=0,
    )

    agent_def = await stage.run(inp, run_dir=tmp_path, client=fake_llm, settings=settings)

    assert isinstance(agent_def, AgentDefinition)
    assert agent_def.refusal_policy.decline_template == (
        "That isn't covered by these policy documents. Please contact HR."
    )
    assert agent_def.name == "BenefitsBot"
    assert agent_def.chunking.size == 256
    assert agent_def.retrieval.top_k == 4

    # Crucial assertion: Calculator was ACCEPTED, Weather was REJECTED by deterministic validator!
    tool_names = [t.name for t in agent_def.tools]
    assert "calculator" in tool_names
    assert "http_api" not in tool_names

    assert "calculator" in agent_def.generation_rationale
    assert "REJECTED" in agent_def.generation_rationale["http_api"]

    # Verify persisted agent_v0.json
    assert (tmp_path / "agent_v0.json").exists()


@pytest.mark.parametrize(
    ("scope", "topics", "document_types", "must_refuse", "expected"),
    [
        (
            "HR policy assistant",
            ["leave entitlements", "expenses", "overtime"],
            ["md"],
            ["live weather"],
            [],
        ),
        (
            "Ship-spares lookup and ordering assistant",
            ["part availability", "prices", "lead times", "minimum orders"],
            ["csv", "md"],
            [],
            ["csv_lookup", "calculator"],
        ),
        (
            "Catalogue lookup assistant",
            ["part-number lookup", "lead times"],
            ["csv"],
            [],
            ["csv_lookup"],
        ),
        (
            "Stock assistant",
            ["stock quantities"],
            ["csv"],
            [],
            ["csv_lookup", "calculator"],
        ),
        (
            "Order cost assistant",
            ["arithmetic totals"],
            ["md"],
            [],
            ["calculator"],
        ),
        (
            "Marine service assistant for live weather",
            ["live weather forecasts"],
            ["md"],
            [],
            ["http_api"],
        ),
        (
            "Contract deadline assistant",
            ["current date", "days until contract deadline"],
            ["md"],
            [],
            ["current_date"],
        ),
        (
            "HR policy assistant",
            ["annual leave entitlements"],
            ["csv"],
            [],
            [],
        ),
    ],
    ids=[
        "hr-no-tools",
        "ship-both-tools",
        "csv-lookup-only",
        "csv-quantity-needs-calculator",
        "calculator-without-csv",
        "live-weather",
        "relative-date",
        "unrelated-csv-does-not-add-tool",
    ],
)
def test_tool_selection_uses_requirements_and_document_manifest(
    scope: str,
    topics: list[str],
    document_types: list[str],
    must_refuse: list[str],
    expected: list[str],
):
    requirements = Requirements(
        scope=scope,
        audience="users",
        tone="concise",
        must_answer_topics=topics,
        must_refuse_topics=must_refuse,
    )
    documents = [
        LoadedDocument(
            filename=f"document.{doc_type}",
            content="",
            doc_type=doc_type,
            size_bytes=0,
        )
        for doc_type in document_types
    ]

    assert infer_required_tool_names(requirements, documents) == expected


@pytest.mark.asyncio
async def test_generator_adds_required_ship_csv_lookup_when_model_omits_it(
    tmp_path: Path,
):
    fake_llm = FakeLLMClient()
    fake_llm.enqueue_json(
        {
            "name": "ShipSupplyBot",
            "system_prompt": "Answer using the supplied parts catalogue.",
            "proposed_tools": [
                {
                    "name": "calculator",
                    "justification": "Calculate order totals from unit prices.",
                    "requirement_ref": "part availability",
                }
            ],
            "refusal_policy": "Refuse requests outside the supported catalogue.",
        }
    )
    requirements = Requirements(
        scope="Ship-spares assistant for catalogue lookups and order pricing.",
        audience="procurement staff",
        tone="concise",
        must_answer_topics=["part availability", "unit prices", "order totals"],
    )
    documents = [
        LoadedDocument(
            filename="spares.csv",
            content="part,unit_price\nSP-3001,48.00",
            doc_type="csv",
            size_bytes=34,
        )
    ]

    agent = await AgentGeneratorStage().run(
        GeneratorInput(
            requirements=requirements,
            groundability=GroundabilitySummary(),
            documents=documents,
        ),
        run_dir=tmp_path,
        client=fake_llm,
        settings=Settings(),
    )

    assert [tool.name for tool in agent.tools] == ["csv_lookup", "calculator"]
    assert set(agent.generation_rationale) == {"csv_lookup", "calculator"}
