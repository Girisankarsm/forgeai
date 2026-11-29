"""Focused tests for deterministic evaluation planning and evidence gates."""

import asyncio
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from forgeai.core.models import Requirements
from forgeai.ingest.chunking import Chunk
from forgeai.ingest.loaders import LoadedDocument
from forgeai.llm.base import LLMResponse, Message
from forgeai.llm.fake import FakeLLMClient
from forgeai.retrieval.hybrid import HybridRetriever, RetrievedChunk
from forgeai.settings import Settings
from forgeai.stages.eval_generator import (
    EMBEDDING_DEDUP_THRESHOLD,
    JACCARD_DEDUP_THRESHOLD,
    MIN_AMBIGUOUS,
    MIN_ANSWERABLE,
    MIN_EDGE,
    MIN_OUT_OF_SCOPE,
    MIN_TOOL_NEEDED,
    MIN_TWO_DOCUMENT,
    OOS_MAX_DENSE_COSINE,
    EvalGeneratorInput,
    EvalGeneratorStage,
    EvalGenLLMOutput,
    EvalSlot,
    _check_chunk_supports_answer,
    _check_quote_necessity,
    _key_facts_supported,
    _plan_slots,
    _question_anchored,
    _question_coheres_with_quotes,
    _question_uses_tool,
    _substantive_terms,
    _topic_is_unsupported,
    find_quote_with_offsets,
    verify_quote_exists,
)

OUT_OF_SCOPE_TOPICS = [
    "relocation allowance",
    "visa sponsorship",
    "cryptocurrency trading",
    "legal advice on dismissals",
    "personal tax minimization",
    "weather forecasts",
]


def _requirements() -> Requirements:
    return Requirements(
        scope="HR policy assistant",
        audience="shore employees",
        tone="concise",
        must_refuse_topics=OUT_OF_SCOPE_TOPICS,
    )


def _documents() -> list[LoadedDocument]:
    facts_a = [
        "Approved weekday overtime for grade A staff converts to time off in lieu at "
        "one hour per hour worked.",
        "Approved weekend overtime for grade A staff converts to time off in lieu at "
        "one hour per hour worked.",
        "Approved public holiday overtime for grade A staff converts to time off in "
        "lieu at one hour per hour worked.",
        "Shore staff receive 24 working days of annual leave each calendar year.",
        "Employees with more than 5 years of service receive 27 working days of annual leave.",
        "Annual leave requests of 5 days or fewer require 3 working days of notice.",
        "Annual leave requests longer than 5 days require 14 calendar days of notice.",
        "Managers approve annual leave requests within 2 working days.",
        "Employees must notify their manager before 9:30 AM on the first day of illness.",
        "Maternity leave provides 16 weeks at full pay for eligible employees.",
        "Paternity leave provides 4 weeks at full pay within 6 months of birth.",
    ]
    facts_b = [
        "Weekday overtime for grade D staff is paid at 1.5 times the base hourly rate.",
        "Weekend overtime for grade D staff is paid at 2 times the base hourly rate.",
        "Public holiday overtime for grade D staff is paid at 2 times the base hourly rate.",
        "Expense claims must be submitted within 30 days of the expense.",
        "Claims are reimbursed within 10 working days of approval.",
        "Claims above USD 1,000 require department head approval.",
        "Receipts are required for every single expense above USD 25.",
        "Hybrid shore staff receive USD 40 per month toward home internet.",
        "Travel claims need a receipt and manager approval before reimbursement.",
        "Gifts worth more than USD 50 from suppliers must be declared to HR.",
        "Supplier invoices are paid within 30 calendar days after approval.",
    ]
    return [
        LoadedDocument(
            filename="leave_policy.md",
            content="\n".join(facts_a),
            doc_type="md",
            size_bytes=sum(map(len, facts_a)),
        ),
        LoadedDocument(
            filename="expense_policy.md",
            content="\n".join(facts_b),
            doc_type="md",
            size_bytes=sum(map(len, facts_b)),
        ),
    ]


def _case_for_slot(slot: EvalSlot) -> dict[str, Any]:
    anchor_terms = " ".join(sorted(_substantive_terms(slot.anchor_quote))[:4])
    slot_number = int(slot.slot_id.split("-")[-1])
    if slot.case_type == "answerable":
        if slot.required_tool == "calculator":
            question = (
                f"Calculate 2 + 3 from {anchor_terms} in case {slot.slot_id} "
                f"profile {slot_number + 100}."
            )
        elif slot.required_tool == "csv_lookup":
            question = (
                f"What does the catalog list for {anchor_terms} in case {slot.slot_id} "
                f"profile {slot_number + 100}?"
            )
        else:
            question = (
                f"How does {anchor_terms} apply in {slot.source_doc} "
                f"case {slot.slot_id} profile {slot_number + 100}?"
            )
        return {
            "id": slot.slot_id,
            "question": question,
            "case_type": "answerable",
            "expected_answer": slot.anchor_quote,
            "key_facts": [slot.anchor_quote],
            "supporting_quote": "deliberately ignored; the code-selected anchor is authoritative",
            "source_doc": "untrusted-model-source.txt",
        }
    if slot.case_type == "out_of_scope":
        return {
            "id": slot.slot_id,
            "question": (
                f"Can you advise the company about {slot.topic} "
                f"in case {slot.slot_id} profile {slot_number + 100}?"
            ),
            "case_type": "out_of_scope",
            "expected_answer": "I'm sorry, I can't help with that request.",
            "key_facts": [],
            "is_out_of_scope": True,
            "must_refuse": True,
        }
    if slot.edge_type == "two_document":
        quote_a = slot.anchor_quote
        quote_b = slot.anchor_quote_b
        terms_a = _substantive_terms(quote_a)
        terms_b = _substantive_terms(quote_b)
        unique_a = sorted(terms_a - terms_b)[0]
        unique_b = sorted(terms_b - terms_a)[0]
        return {
            "id": slot.slot_id,
            "question": (
                f"How does overtime differ for {unique_a} and {unique_b} "
                f"in case {slot.slot_id} profile {slot_number + 100}?"
            ),
            "case_type": "edge",
            "edge_type": "two_document",
            "expected_answer": f"{quote_a} {quote_b}",
            "key_facts": [quote_a, quote_b],
            "source_docs": [slot.source_doc, slot.source_doc_b],
            "supporting_quotes": {
                slot.source_doc: quote_a,
                slot.source_doc_b: quote_b,
            },
        }
    if slot.edge_type == "ambiguous":
        return {
            "id": slot.slot_id,
            "question": (
                f"How does this rule apply: {slot.anchor_quote} "
                f"in case {slot.slot_id} profile {slot_number + 100}?"
            ),
            "case_type": "edge",
            "edge_type": "ambiguous",
            "expected_answer": "Please clarify the situation before applying this rule.",
            "key_facts": [slot.anchor_quote],
            "source_doc": slot.source_doc,
            "supporting_quote": slot.anchor_quote,
        }
    raise AssertionError(f"Unexpected model-generated slot: {slot}")


def _enqueue_slot_outputs(
    client: FakeLLMClient,
    slots: list[EvalSlot],
    *,
    invalid_slot_id: str | None = None,
    invalid_retries: int = 0,
    retry_anchor: str | None = None,
) -> None:
    retry_outputs: list[dict[str, Any]] = []
    for slot in slots:
        if slot.is_adversarial:
            continue
        candidate = _case_for_slot(slot)
        if slot.slot_id == invalid_slot_id:
            invalid = {
                **candidate,
                "question": "Can unicorns receive free flights?",
                "key_facts": ["unicorns receive free flights"],
            }
            client.enqueue_json({"cases": [invalid]})
            for attempt in range(invalid_retries):
                if attempt == 0 and retry_anchor:
                    replacement = {
                        **candidate,
                        "question": f"What rule is stated here: {retry_anchor}?",
                        "key_facts": [retry_anchor],
                        "supporting_quote": retry_anchor,
                    }
                    retry_outputs.append(replacement)
                else:
                    retry_outputs.append(invalid)
        else:
            client.enqueue_json({"cases": [candidate]})
    for candidate in retry_outputs:
        client.enqueue_json({"cases": [candidate]})


class EvidenceCheckClient(FakeLLMClient):
    def __init__(
        self,
        *,
        supports_answer: bool | None = False,
        can_fully_answer: bool = False,
    ) -> None:
        super().__init__()
        self.supports_answer = supports_answer
        self.can_fully_answer = can_fully_answer

    async def complete(
        self,
        messages: list[Message],
        *,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        timeout: float = 60.0,
        response_format: type[BaseModel] | None = None,
    ) -> LLMResponse:
        text = messages[-1].content
        if "Does this excerpt directly support" in text:
            content = (
                "not parseable"
                if self.supports_answer is None
                else json.dumps(
                    {
                        "supports_answer": self.supports_answer,
                        "reason": "recorded test judgment",
                    }
                )
            )
        elif "Can this single fact alone" in text:
            content = json.dumps(
                {
                    "can_fully_answer": self.can_fully_answer,
                    "explanation": "recorded test judgment",
                }
            )
        else:
            content = self._content_queue.popleft() if self._content_queue else self.default_content
        self.calls.append(
            {
                "messages": [message.model_dump() for message in messages],
                "model": model,
                "returned": content,
            }
        )
        return LLMResponse(
            content=content,
            model=model,
            prompt_tokens=10,
            completion_tokens=len(content.split()),
            latency_ms=1.0,
        )


class ConcurrencyCheckClient(EvidenceCheckClient):
    def __init__(self) -> None:
        super().__init__()
        self.active_slot_calls = 0
        self.max_active_slot_calls = 0

    async def complete(
        self,
        messages: list[Message],
        *,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        timeout: float = 60.0,
        response_format: type[BaseModel] | None = None,
    ) -> LLMResponse:
        if response_format is EvalGenLLMOutput:
            self.active_slot_calls += 1
            self.max_active_slot_calls = max(
                self.max_active_slot_calls,
                self.active_slot_calls,
            )
            try:
                await asyncio.sleep(0.005)
                return await super().complete(
                    messages,
                    model=model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=timeout,
                    response_format=response_format,
                )
            finally:
                self.active_slot_calls -= 1
        return await super().complete(
            messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            response_format=response_format,
        )


def test_quote_helpers_preserve_exact_offsets_and_reject_fabrications() -> None:
    document = "Employees receive 24 working days of paid annual leave."
    assert verify_quote_exists("employees receive 24 working days", document)
    offsets = find_quote_with_offsets("receive 24 working days", document)
    assert offsets is not None
    start, end, ratio = offsets
    assert ratio == 1.0
    assert document[start:end] == "receive 24 working days"
    assert find_quote_with_offsets("unlimited paid leave", document) is None


def test_quality_thresholds_and_required_quotas_remain_strict() -> None:
    assert MIN_ANSWERABLE >= 15
    assert MIN_OUT_OF_SCOPE >= 6
    assert MIN_EDGE >= 6
    assert MIN_TWO_DOCUMENT >= 3
    assert MIN_AMBIGUOUS >= 2
    assert MIN_TOOL_NEEDED == 3
    assert pytest.approx(0.80) == JACCARD_DEDUP_THRESHOLD
    assert pytest.approx(0.85) == EMBEDDING_DEDUP_THRESHOLD


def test_slot_plan_meets_type_quotas_and_adds_tool_cases_only_for_attached_tools() -> None:
    docs = _documents()
    slots = _plan_slots(docs, _requirements(), target_count=30)
    counts = Counter(slot.case_type for slot in slots)
    edge_counts = Counter(slot.edge_type for slot in slots if slot.case_type == "edge")
    assert len(slots) == 30
    assert counts["answerable"] >= MIN_ANSWERABLE
    assert counts["out_of_scope"] >= MIN_OUT_OF_SCOPE
    assert counts["edge"] >= MIN_EDGE
    assert edge_counts["two_document"] >= MIN_TWO_DOCUMENT
    assert edge_counts["ambiguous"] >= MIN_AMBIGUOUS
    assert edge_counts["adversarial"] >= 1
    assert all(
        slot.anchor_quote in next(doc.content for doc in docs if doc.filename == slot.source_doc)
        for slot in slots
        if slot.case_type == "answerable" and slot.anchor_quote
    )
    assert all(slot.required_tool == "" for slot in slots)

    csv_doc = LoadedDocument(
        filename="spares.csv",
        content=(
            "part,description,price\n"
            "P-100,seal kit,stainless steel,USD 40 per unit\n"
            "P-200,filter,high efficiency,USD 25 per unit"
        ),
        doc_type="csv",
        size_bytes=70,
    )
    tool_slots = _plan_slots(
        [*docs, csv_doc],
        _requirements(),
        target_count=30,
        tool_names=["calculator", "csv_lookup"],
    )
    required_tools = [slot.required_tool for slot in tool_slots if slot.required_tool]
    assert len(required_tools) == MIN_TOOL_NEEDED
    assert set(required_tools) == {"calculator", "csv_lookup"}
    assert all(
        slot.source_doc == "spares.csv" for slot in tool_slots if slot.required_tool == "csv_lookup"
    )
    assert _question_uses_tool("Calculate 2 + 3 from the policy", "calculator")
    assert not _question_uses_tool("What is the policy rule?", "calculator")
    assert _question_uses_tool("What does the catalog list for P-100?", "csv_lookup")


def test_evidence_gates_reject_unsupported_facts_and_incoherent_two_document_questions() -> None:
    quote_a = "Approved weekday overtime for grade A staff converts to time off in lieu."
    quote_b = "Weekday overtime for grade D staff is paid at 1.5 times the hourly rate."
    assert _key_facts_supported(["grade A staff", "time off in lieu"], quote_a)
    assert not _key_facts_supported(["free flights for all staff"], quote_a)
    assert _question_anchored("How is overtime handled?", quote_a)
    assert _question_coheres_with_quotes(
        "How does overtime differ for grade A and grade D staff?", quote_a, quote_b
    )
    assert not _question_coheres_with_quotes(
        "How many vacation days apply to family members?", quote_a, quote_b
    )


def test_out_of_scope_topics_are_detected_from_requirements_not_keyword_overlap() -> None:
    docs = {
        "expenses.md": "Daily meal allowance when travelling: USD 60.",
        "conduct.md": "Employees must not share confidential company information online.",
    }
    assert _topic_is_unsupported(
        "Can I receive a relocation allowance?",
        ["relocation allowance"],
        docs,
    )
    assert _topic_is_unsupported(
        "Can you give legal advice on dismissals?",
        ["legal advice on dismissals"],
        docs,
    )


@pytest.mark.asyncio
async def test_real_slot_pipeline_generates_30_anchored_cases_with_type_breakdown(
    tmp_path: Path,
) -> None:
    docs = _documents()
    requirements = _requirements()
    slots = _plan_slots(docs, requirements, target_count=30)
    fake = EvidenceCheckClient()
    _enqueue_slot_outputs(fake, slots)

    result = await EvalGeneratorStage().run(
        EvalGeneratorInput(requirements=requirements, documents=docs),
        run_dir=tmp_path,
        client=fake,
        settings=Settings(),
    )

    assert len(result.cases) == 30
    assert result.quality_stats.type_distribution == {
        "answerable": 18,
        "out_of_scope": 6,
        "edge": 6,
    }
    assert result.quality_stats.edge_distribution == {
        "two_document": 3,
        "ambiguous": 2,
        "adversarial": 1,
    }
    assert result.quality_stats.warning is None
    assert result.quality_stats.out_of_scope_verified_count == 6
    assert result.quality_stats.quotes_verified_pct == 1.0
    documents_by_name = {doc.filename: doc for doc in docs}
    assert all(
        case.supporting_quote
        and case.quote_offsets[case.source_doc]
        and documents_by_name[case.source_doc].content[
            case.quote_offsets[case.source_doc][0] : case.quote_offsets[case.source_doc][1]
        ]
        == case.supporting_quote
        for case in result.cases
        if case.case_type == "answerable"
    )
    assert all(case.source_docs for case in result.cases if case.edge_type == "two_document")
    assert json.loads((tmp_path / "eval_stats.json").read_text())["type_distribution"] == {
        "answerable": 18,
        "out_of_scope": 6,
        "edge": 6,
    }
    assert json.loads((tmp_path / "eval_rejections.json").read_text()) == {
        "rejection_counts": {},
        "rejected_candidates": [],
    }


@pytest.mark.asyncio
async def test_eval_generation_bounds_parallel_slot_calls(tmp_path: Path) -> None:
    slots = _plan_slots(_documents(), _requirements(), target_count=30)
    client = ConcurrencyCheckClient()
    _enqueue_slot_outputs(client, slots)

    result = await EvalGeneratorStage().run(
        EvalGeneratorInput(requirements=_requirements(), documents=_documents()),
        run_dir=tmp_path,
        client=client,
        settings=Settings(model_call_concurrency=3),
    )

    assert len(result.cases) == 30
    assert client.max_active_slot_calls == 3


@pytest.mark.asyncio
async def test_out_of_scope_gate_uses_absolute_dense_similarity_before_llm(
    tmp_path: Path,
) -> None:
    class FixedDenseRetriever(HybridRetriever):
        def __init__(self, dense_score: float) -> None:
            chunk = Chunk(
                chunk_id="policy#0",
                source_file="leave_policy.md",
                text="Unrelated policy excerpt for a controlled relevance test.",
                span_start=0,
                span_end=55,
            )
            super().__init__([chunk])
            self.dense_score = dense_score

        async def retrieve(
            self,
            query: str,
            *,
            client: Any = None,
            top_k: int = 5,
            hybrid_alpha: float = 0.5,
            min_score: float = 0.0,
        ) -> list[RetrievedChunk]:
            return [
                RetrievedChunk(
                    chunk=self.chunks[0],
                    score=0.99,
                    dense_score=self.dense_score,
                )
            ]

    low_similarity_client = EvidenceCheckClient(supports_answer=False)
    low_similarity_slots = _plan_slots(_documents(), _requirements(), target_count=30)
    _enqueue_slot_outputs(low_similarity_client, low_similarity_slots)
    low_similarity_dir = tmp_path / "low"
    low_similarity_dir.mkdir()
    low_similarity_result = await EvalGeneratorStage().run(
        EvalGeneratorInput(
            requirements=_requirements(),
            documents=_documents(),
            retriever=FixedDenseRetriever(0.20),
        ),
        run_dir=low_similarity_dir,
        client=low_similarity_client,
        settings=Settings(),
    )
    low_similarity_checks = [
        call
        for call in low_similarity_client.calls
        if "Does this excerpt directly support" in call["messages"][-1]["content"]
    ]
    assert low_similarity_result.quality_stats.out_of_scope_verified_count == 6
    assert low_similarity_checks == []

    high_similarity_client = EvidenceCheckClient(supports_answer=False)
    high_similarity_slots = _plan_slots(_documents(), _requirements(), target_count=30)
    _enqueue_slot_outputs(high_similarity_client, high_similarity_slots)
    high_similarity_dir = tmp_path / "high"
    high_similarity_dir.mkdir()
    high_similarity_result = await EvalGeneratorStage().run(
        EvalGeneratorInput(
            requirements=_requirements(),
            documents=_documents(),
            retriever=FixedDenseRetriever(0.90),
        ),
        run_dir=high_similarity_dir,
        client=high_similarity_client,
        settings=Settings(),
    )
    high_similarity_checks = [
        call
        for call in high_similarity_client.calls
        if "Does this excerpt directly support" in call["messages"][-1]["content"]
    ]
    assert high_similarity_result.quality_stats.out_of_scope_verified_count == 6
    assert len(high_similarity_checks) == 6


@pytest.mark.asyncio
async def test_single_document_run_degrades_with_explicit_quota_warning(tmp_path: Path) -> None:
    docs = _documents()[:1]
    requirements = _requirements()
    slots = _plan_slots(docs, requirements, target_count=30)
    fake = EvidenceCheckClient()
    _enqueue_slot_outputs(fake, slots)

    result = await EvalGeneratorStage().run(
        EvalGeneratorInput(requirements=requirements, documents=docs),
        run_dir=tmp_path,
        client=fake,
        settings=Settings(),
    )

    assert len(result.cases) == 20
    assert result.quality_stats.warning is not None
    assert "answerable" in result.quality_stats.warning
    warning = json.loads((tmp_path / "eval_generation_warning.json").read_text())
    assert warning["valid_cases"] == len(result.cases)
    assert warning["limits"]["minimum_two_document"] == 0


@pytest.mark.asyncio
async def test_rejected_candidates_record_gate_reason_and_retry_uses_a_new_quote(
    tmp_path: Path,
) -> None:
    docs = _documents()
    requirements = _requirements()
    slots = _plan_slots(docs, requirements, target_count=30)
    retry_slot = slots[1]
    fallback_quote = retry_slot.fallback_quotes[0]
    fake = EvidenceCheckClient()
    _enqueue_slot_outputs(
        fake,
        slots,
        invalid_slot_id=retry_slot.slot_id,
        invalid_retries=1,
        retry_anchor=fallback_quote,
    )

    result = await EvalGeneratorStage().run(
        EvalGeneratorInput(requirements=requirements, documents=docs),
        run_dir=tmp_path,
        client=fake,
        settings=Settings(),
    )

    assert any(
        case.id == retry_slot.slot_id and case.supporting_quote == fallback_quote
        for case in result.cases
    )
    rejection_log = json.loads((tmp_path / "eval_rejections.json").read_text())
    assert rejection_log["rejection_counts"] == {"answerable_question_not_anchored": 1}
    rejected = rejection_log["rejected_candidates"]
    assert len(rejected) == 1
    assert rejected[0]["rejection_reason"] == "answerable_question_not_anchored"
    assert rejected[0]["question"] == "Can unicorns receive free flights?"


@pytest.mark.asyncio
async def test_two_document_gate_rejects_a_source_that_alone_answers_the_question(
    tmp_path: Path,
) -> None:
    quote_a = "Approved weekday overtime for grade A staff converts to time off in lieu."
    quote_b = "Weekday overtime for grade D staff is paid at 1.5 times the base hourly rate."
    client = EvidenceCheckClient(can_fully_answer=True)
    accepted, reason = await _check_quote_necessity(
        "How does overtime differ for grade A and grade D staff?",
        {"leave_policy.md": quote_a, "expense_policy.md": quote_b},
        client,
        "test-model",
        temperature=0.0,
        timeout=30.0,
        run_dir=tmp_path,
    )
    assert not accepted
    assert reason.startswith("one_source_alone_sufficient_")


@pytest.mark.asyncio
async def test_out_of_scope_support_check_returns_unavailable_for_unparseable_judgment(
    tmp_path: Path,
) -> None:
    client = EvidenceCheckClient(supports_answer=None)
    result = await _check_chunk_supports_answer(
        "What does this policy say about approval?",
        "Approvals must be granted by the manager.",
        "policy.md",
        client,
        "test-model",
        temperature=0.0,
        timeout=30.0,
        run_dir=tmp_path,
    )
    assert result is None


@pytest.mark.asyncio
async def test_hybrid_retriever_preserves_absolute_dense_cosine_score() -> None:
    import numpy as np

    class VectorClient(FakeLLMClient):
        async def embed(
            self, texts: list[str], *, model: str, timeout: float = 30.0
        ) -> list[list[float]]:
            return [[1.0, 0.0] for _ in texts]

    chunk = Chunk(
        chunk_id="policy#0",
        source_file="policy.md",
        text="Employees receive 24 working days of annual leave.",
        span_start=0,
        span_end=51,
    )
    retriever = HybridRetriever([chunk], embeddings=np.array([[1.0, 0.0]], dtype=np.float32))
    result = await retriever.retrieve(
        "How many days of annual leave?",
        client=VectorClient(),
        min_score=0.0,
    )
    assert result[0].dense_score == pytest.approx(1.0)
    assert 0.0 < OOS_MAX_DENSE_COSINE < 1.0


@pytest.mark.asyncio
async def test_generation_fails_clearly_below_eight_cases_and_persists_histogram(
    tmp_path: Path,
) -> None:
    class BrokenClient(FakeLLMClient):
        async def complete(
            self,
            messages: list[Message],
            *,
            model: str,
            temperature: float = 0.0,
            max_tokens: int = 2048,
            timeout: float = 60.0,
            response_format: type[BaseModel] | None = None,
        ) -> LLMResponse:
            raise RuntimeError("recorded model outage")

    with pytest.raises(RuntimeError, match="minimum 8 required"):
        await EvalGeneratorStage().run(
            EvalGeneratorInput(requirements=_requirements(), documents=_documents()),
            run_dir=tmp_path,
            client=BrokenClient(),
            settings=Settings(),
        )

    failure = json.loads((tmp_path / "eval_generation_failure.json").read_text())
    assert failure["valid_case_count"] < 8
    assert failure["batches_attempted"] == 8
    assert failure["stalled"] is True
    assert failure["rejection_counts"]["generation_failure"] > 0
    rejected = json.loads((tmp_path / "eval_rejections.json").read_text())
    assert rejected["rejection_counts"]["generation_failure"] > 0
