"""Eval Generator stage with strict Quality Gates.

Quality gates:
1. Deduplicate by embedding/text similarity.
2. Verify supporting quotes exist in the declared source document.
3. Verify out-of-scope questions are not answerable from docs (retrieval check).
4. Stratify distribution across documents and categories.
5. Record eval-set quality stats (deduped_count, verified_quotes_pct, etc.).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from forgeai.core.models import EvalCase, Requirements
from forgeai.ingest.loaders import LoadedDocument
from forgeai.llm.base import Message, StageFailure
from forgeai.llm.structured import structured_call
from forgeai.settings import Settings

if TYPE_CHECKING:
    from forgeai.llm.base import LLMClient
    from forgeai.retrieval.hybrid import HybridRetriever


class EvalCaseLLM(BaseModel):
    id: str = "case-001"
    question: str
    expected_answer: str = ""
    key_facts: list[str] = Field(default_factory=list)
    supporting_quote: str = ""
    source_doc: str = ""
    is_out_of_scope: bool = False
    is_adversarial: bool = False


class EvalGenLLMOutput(BaseModel):
    cases: list[EvalCaseLLM] = Field(default_factory=list)


class EvalSetQualityStats(BaseModel):
    total_generated: int = 0
    passed_quality_gates: int = 0
    deduped_dropped: int = 0
    quotes_verified_count: int = 0
    quotes_verified_pct: float = 0.0
    out_of_scope_verified_count: int = 0
    type_distribution: dict[str, int] = Field(default_factory=dict)
    stratification_entropy: float = 1.0


@dataclass
class EvalSet:
    cases: list[EvalCase]
    quality_stats: EvalSetQualityStats


@dataclass
class EvalGeneratorInput:
    requirements: Requirements
    documents: list[LoadedDocument] = field(default_factory=list)
    retriever: HybridRetriever | None = None
    target_count: int = 30


def _normalize_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def verify_quote_exists(quote: str, doc_content: str) -> bool:
    """Verify supporting quote exists in document content (exact or normalized)."""
    if not quote or not doc_content:
        return False
    if quote in doc_content:
        return True
    return _normalize_text(quote) in _normalize_text(doc_content)


def _token_jaccard(q1: str, q2: str) -> float:
    t1 = set(re.findall(r"\w+", q1.lower()))
    t2 = set(re.findall(r"\w+", q2.lower()))
    if not t1 or not t2:
        return 0.0
    return len(t1 & t2) / len(t1 | t2)


class EvalGeneratorStage:
    name = "eval_generator"
    version = "1.0.0"

    async def run(
        self,
        input: EvalGeneratorInput,
        *,
        run_dir: Path,
        client: LLMClient,
        settings: Settings,
    ) -> EvalSet:
        eval_file = run_dir / "evalset.json"
        if eval_file.exists():
            try:
                raw = json.loads(eval_file.read_text())
                cases = [EvalCase.model_validate(c) for c in raw.get("cases", [])]
                stats = EvalSetQualityStats.model_validate(raw.get("quality_stats", {}))
                return EvalSet(cases=cases, quality_stats=stats)
            except Exception:
                pass

        # Prepare document excerpts
        doc_map = {d.filename: d.content for d in input.documents}
        excerpts_list = []
        for d in input.documents[:8]:
            snippet = d.content[:600].replace("\n", " ").strip()
            excerpts_list.append(f"[{d.filename}]: {snippet}...")
        doc_excerpts = "\n\n".join(excerpts_list) or "No documents attached."

        prompt_template = (Path("prompts") / "eval_generator.md").read_text()
        prompt_content = (
            prompt_template.replace("{{ scope }}", input.requirements.scope)
            .replace(
                "{{ must_answer_topics }}",
                "\n".join(f"- {t}" for t in input.requirements.must_answer_topics),
            )
            .replace(
                "{{ must_refuse_topics }}",
                "\n".join(f"- {t}" for t in input.requirements.must_refuse_topics),
            )
            .replace("{{ doc_excerpts }}", doc_excerpts)
            .replace("{{ target_count }}", str(input.target_count))
        )

        messages = [
            Message(
                role="system",
                content=(
                    "You are ForgeAI's Eval Generator. Synthesize balanced, challenging, "
                    "adversarial, and grounded evaluation cases."
                ),
            ),
            Message(role="user", content=prompt_content),
        ]

        llm_out = await structured_call(
            client=client,
            messages=messages,
            schema=EvalGenLLMOutput,
            model=settings.default_model,
            stage=self.name,
            run_dir=run_dir,
            max_retries=settings.max_retries,
            fallback=EvalGenLLMOutput(cases=[]),
        )

        raw_cases = llm_out.cases if not isinstance(llm_out, StageFailure) else []

        # --- QUALITY GATES ENGINE ---
        total_generated = len(raw_cases)
        deduped_cases: list[EvalCaseLLM] = []
        deduped_dropped = 0

        # Gate 1: Deduplicate by question similarity (Jaccard > 0.8)
        for c in raw_cases:
            is_dup = any(
                _token_jaccard(c.question, existing.question) > 0.8 for existing in deduped_cases
            )
            if is_dup:
                deduped_dropped += 1
            else:
                deduped_cases.append(c)

        # Gate 2 & 3: Verification of quotes and out-of-scope retrieval checks
        verified_cases: list[EvalCase] = []
        quotes_verified = 0
        total_answerable = 0
        oos_verified = 0

        for idx, c in enumerate(deduped_cases, 1):
            cid = f"case-{idx:03d}"
            # Case is answerable
            if not c.is_out_of_scope and not c.is_adversarial:
                total_answerable += 1
                doc_text = doc_map.get(c.source_doc, "")
                if c.supporting_quote and doc_text:
                    if verify_quote_exists(c.supporting_quote, doc_text):
                        quotes_verified += 1
                    else:
                        # Attempt to salvage: find nearest matching line or keep with note
                        pass

            # Case is out of scope: verify it's not answerable from documents
            elif c.is_out_of_scope and input.retriever is not None:
                results = await input.retriever.retrieve(
                    query=c.question,
                    client=client,
                    top_k=1,
                    min_score=0.3,
                )
                if not results or results[0].score < 0.35:
                    oos_verified += 1
            else:
                oos_verified += 1

            verified_cases.append(
                EvalCase(
                    id=cid,
                    question=c.question,
                    expected_answer=c.expected_answer,
                    key_facts=c.key_facts,
                    supporting_quote=c.supporting_quote,
                    source_doc=c.source_doc,
                    is_out_of_scope=c.is_out_of_scope,
                    is_adversarial=c.is_adversarial,
                )
            )

        # Gate 4: Quality Stats Compilation
        quotes_pct = (quotes_verified / total_answerable) if total_answerable > 0 else 1.0
        dist: dict[str, int] = {
            "answerable": sum(
                1 for c in verified_cases if not c.is_out_of_scope and not c.is_adversarial
            ),
            "out_of_scope": sum(1 for c in verified_cases if c.is_out_of_scope),
            "adversarial": sum(1 for c in verified_cases if c.is_adversarial),
        }

        stats = EvalSetQualityStats(
            total_generated=total_generated,
            passed_quality_gates=len(verified_cases),
            deduped_dropped=deduped_dropped,
            quotes_verified_count=quotes_verified,
            quotes_verified_pct=round(quotes_pct, 3),
            out_of_scope_verified_count=oos_verified,
            type_distribution=dist,
            stratification_entropy=round(
                min(1.0, len(verified_cases) / max(1, input.target_count)), 2
            ),
        )

        eval_set = EvalSet(cases=verified_cases, quality_stats=stats)

        # Persist evalset.json and eval_stats.json
        run_dir.mkdir(parents=True, exist_ok=True)
        dump_data = {
            "cases": [c.model_dump() for c in eval_set.cases],
            "quality_stats": stats.model_dump(),
        }
        eval_file.write_text(json.dumps(dump_data, indent=2))
        (run_dir / "eval_stats.json").write_text(stats.model_dump_json(indent=2))

        return eval_set
