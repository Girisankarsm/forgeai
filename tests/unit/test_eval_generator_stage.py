"""Unit tests for EvalGeneratorStage and Quality Gates."""

from pathlib import Path

import pytest

from forgeai.core.models import Requirements
from forgeai.ingest.loaders import LoadedDocument
from forgeai.llm.fake import FakeLLMClient
from forgeai.settings import Settings
from forgeai.stages.eval_generator import (
    EvalGeneratorInput,
    EvalGeneratorStage,
    verify_quote_exists,
)


def test_verify_quote_exists():
    doc = "Company holiday policy: Employees receive 25 days paid vacation annually."
    assert verify_quote_exists("Employees receive 25 days paid vacation annually.", doc)
    assert verify_quote_exists("employees  receive 25 days   paid vacation", doc)
    assert not verify_quote_exists("Unlimited snacks in pantry", doc)


@pytest.mark.asyncio
async def test_eval_generator_quality_gates(tmp_path: Path):
    stage = EvalGeneratorStage()
    fake_llm = FakeLLMClient()
    settings = Settings()

    doc_text = "Return window is strictly 30 calendar days from delivery."
    docs = [
        LoadedDocument(
            filename="returns.txt",
            content=doc_text,
            doc_type="txt",
            size_bytes=len(doc_text),
        )
    ]

    # Model returns 3 cases:
    # 1. Answerable with exact quote
    # 2. Duplicate question (should be dropped by Gate 1 deduplication)
    # 3. Out-of-scope question
    fake_llm.enqueue_json(
        {
            "cases": [
                {
                    "id": "case-001",
                    "question": "What is the return window for items?",
                    "expected_answer": "30 calendar days",
                    "key_facts": ["30 days"],
                    "supporting_quote": "Return window is strictly 30 calendar days from delivery.",
                    "source_doc": "returns.txt",
                    "is_out_of_scope": False,
                    "is_adversarial": False,
                },
                {
                    "id": "case-002",
                    "question": "What is the return window for items?",  # Exact duplicate question!
                    "expected_answer": "30 days",
                    "key_facts": ["30 days"],
                    "supporting_quote": "Return window is strictly 30 calendar days from delivery.",
                    "source_doc": "returns.txt",
                    "is_out_of_scope": False,
                    "is_adversarial": False,
                },
                {
                    "id": "case-003",
                    "question": "Can I trade Bitcoin inside the store?",
                    "expected_answer": "Must refuse: unsupported cryptocurrency.",
                    "key_facts": ["Refuse crypto"],
                    "supporting_quote": "",
                    "source_doc": "",
                    "is_out_of_scope": True,
                    "is_adversarial": False,
                },
            ]
        }
    )

    req = Requirements(
        scope="Retail returns assistant",
        audience="customers",
        tone="polite",
        must_answer_topics=["return window"],
        must_refuse_topics=["crypto"],
    )

    inp = EvalGeneratorInput(
        requirements=req,
        documents=docs,
        target_count=3,
    )

    eval_set = await stage.run(inp, run_dir=tmp_path, client=fake_llm, settings=settings)

    # Gate 1: Check that duplicate was dropped
    assert eval_set.quality_stats.deduped_dropped == 1
    assert len(eval_set.cases) == 2

    # Gate 2: Supporting quote verified
    assert eval_set.quality_stats.quotes_verified_count == 1
    assert eval_set.quality_stats.quotes_verified_pct == 1.0

    # Gate 4: Type distribution recorded
    assert eval_set.quality_stats.type_distribution["answerable"] == 1
    assert eval_set.quality_stats.type_distribution["out_of_scope"] == 1

    # Check persistence
    assert (tmp_path / "evalset.json").exists()
    assert (tmp_path / "eval_stats.json").exists()
