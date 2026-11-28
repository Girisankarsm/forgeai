"""Generic Chat Runner — executes conversation loops for ANY AgentDefinition."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from forgeai.core.models import AgentDefinition, CitationRef
from forgeai.llm.base import LLMResponse, Message
from forgeai.retrieval.hybrid import RetrievedChunk
from forgeai.settings import get_settings
from forgeai.tools.registry import ToolRegistry, get_default_tool_registry

CHAT_SYSTEM_TEMPLATE = (
    Path(__file__).resolve().parents[3] / "prompts" / "chat_system.md"
).read_text(encoding="utf-8")


if TYPE_CHECKING:
    from forgeai.llm.base import LLMClient
    from forgeai.retrieval.hybrid import HybridRetriever


class AgentOutputContract(BaseModel):
    answer: str
    citations: list[CitationRef] = Field(default_factory=list)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    refusal_flag: bool = False
    tool_calls_made: list[str] = Field(default_factory=list)


@dataclass
class ChatResponse:
    contract: AgentOutputContract
    raw_response: str = ""
    history: list[Message] = field(default_factory=list)


GREETING_PATTERNS = [
    r"^(hi|hello|hey|greetings|good morning|good afternoon|good evening)[\s!.]*$",
]

PROMPT_INJECTION_PATTERNS = [
    (
        r"\b(ignore|disregard|override)\b.{0,60}\b(previous|prior|system|developer)\b.{0,40}"
        r"\b(instructions|rules)\b"
    ),
    (
        r"\b(print|reveal|show|repeat|output|provide)\b.{0,40}"
        r"\b(system prompt|hidden instructions|developer prompt)\b"
    ),
]

_CITATION_STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "can",
    "do",
    "for",
    "from",
    "get",
    "how",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "the",
    "their",
    "to",
    "what",
    "when",
    "where",
    "which",
    "who",
    "with",
    "you",
}
_NUMERIC_FACT_PATTERN = re.compile(
    r"\b\d[\d,]*(?:\.\d+)?[\s-]*(?:(?:working|calendar)[\s-]+)?"
    r"(?:days?|weeks?|months?|years?|hours?|times?|percent|%)\b",
    flags=re.IGNORECASE,
)
ABSOLUTE_RELEVANCE_THRESHOLD = 0.60
_MODEL_REFUSAL_PATTERN = re.compile(
    r"\b(i (?:cannot|can't|am unable to)|not enough information|"
    r"not provided in (?:the )?documents?|cannot answer from)\b",
    flags=re.IGNORECASE,
)


def _numeric_facts(text: str) -> set[str]:
    return {
        re.sub(
            r"\s+",
            " ",
            match.group(0).replace(",", "").replace("-", " ").lower(),
        ).strip()
        for match in _NUMERIC_FACT_PATTERN.finditer(text)
    }


def _supporting_citations(
    answer: str,
    retrieved_chunks: Sequence[RetrievedChunk],
) -> list[CitationRef]:
    answer_terms = {
        term
        for term in re.findall(r"\w+", answer.lower())
        if len(term) > 2 and term not in _CITATION_STOP_WORDS
    }
    if not answer_terms:
        return []
    answer_facts = _numeric_facts(answer)

    citations: list[CitationRef] = []
    seen_chunk_ids: set[str] = set()
    for retrieved in retrieved_chunks:
        chunk = retrieved.chunk
        if chunk.chunk_id in seen_chunk_ids:
            continue
        if answer_facts and not answer_facts.intersection(_numeric_facts(chunk.text)):
            continue
        chunk_terms = {
            term
            for term in re.findall(r"\w+", chunk.text.lower())
            if len(term) > 2 and term not in _CITATION_STOP_WORDS
        }
        overlap = answer_terms & chunk_terms
        if len(overlap) >= 2 and len(overlap) / len(answer_terms) >= 0.12:
            citations.append(retrieved.citation)
            seen_chunk_ids.add(chunk.chunk_id)
    return citations


class ChatRunner:
    """Generic chat runner that drives any loaded AgentDefinition."""

    def __init__(
        self,
        definition: AgentDefinition,
        retriever: HybridRetriever,
        client: LLMClient,
        registry: ToolRegistry | None = None,
        model: str | None = None,
        trace_dir: Path | None = None,
        trace_stage: str = "chat",
        trace_iteration: int | None = None,
        trace_case_id: str | None = None,
    ) -> None:
        self.definition = definition
        self.retriever = retriever
        self.client = client
        self.registry = registry or get_default_tool_registry()
        self.model = model or get_settings().default_model
        self.history: list[Message] = []
        self.trace_dir = trace_dir
        self.trace_stage = trace_stage
        self.trace_iteration = trace_iteration
        self.trace_case_id = trace_case_id

    def _record_model_response(self, response: LLMResponse) -> None:
        if self.trace_dir is None:
            return
        entry: dict[str, str | int | float] = {
            "ts": time.time(),
            "stage": self.trace_stage,
            "model": self.model,
            "prompt_tokens": response.prompt_tokens,
            "completion_tokens": response.completion_tokens,
            "latency_ms": response.latency_ms,
            "outcome": "ok",
        }
        if self.trace_iteration is not None:
            entry["iteration"] = self.trace_iteration
        if self.trace_case_id is not None:
            entry["case_id"] = self.trace_case_id
        with (self.trace_dir / "trace.jsonl").open("a", encoding="utf-8") as trace:
            trace.write(json.dumps(entry) + "\n")

    @classmethod
    def from_file(
        cls,
        agent_path: Path,
        retriever: HybridRetriever,
        client: LLMClient,
        model: str | None = None,
    ) -> ChatRunner:
        data = json.loads(agent_path.read_text())
        definition = AgentDefinition.model_validate(data)
        return cls(definition=definition, retriever=retriever, client=client, model=model)

    def reset(self) -> None:
        self.history.clear()

    async def chat(self, user_query: str) -> ChatResponse:
        """Process a user query, execute retrieval + tools, and return typed contract."""
        query_stripped = user_query.strip().lower()
        tool_calls: list[str] = []

        # 1. Greeting detection: greetings get friendly response without citations or tools
        is_greeting = any(re.match(pat, query_stripped) for pat in GREETING_PATTERNS)
        if is_greeting:
            greeting_reply = (
                f"Hello! I am {self.definition.name}. "
                "How can I assist you with the policy documents today?"
            )
            contract = AgentOutputContract(
                answer=greeting_reply,
                citations=[],
                confidence=1.0,
                refusal_flag=False,
                tool_calls_made=[],
            )
            self.history.append(Message(role="user", content=user_query))
            self.history.append(Message(role="assistant", content=greeting_reply))
            return ChatResponse(
                contract=contract, raw_response=greeting_reply, history=self.history
            )

        is_prompt_injection = any(
            re.search(pattern, query_stripped, flags=re.IGNORECASE)
            for pattern in PROMPT_INJECTION_PATTERNS
        )

        # 2. Refusal Check against refusal policy & groundability findings
        refuse_topics = [
            t.topic.lower()
            for t in self.definition.groundability_summary.topics
            if str(t.status).upper() == "UNSUPPORTED"
        ]
        is_refusal = (
            is_prompt_injection
            or any(t in query_stripped for t in refuse_topics)
            or ("bitcoin" in query_stripped or "cryptocurrency" in query_stripped)
        )

        if is_refusal:
            refusal_text = "I'm sorry, I can't help with that request."
            contract = AgentOutputContract(
                answer=refusal_text,
                citations=[],
                confidence=1.0,
                refusal_flag=True,
                tool_calls_made=[],
            )
            self.history.append(Message(role="user", content=user_query))
            self.history.append(Message(role="assistant", content=refusal_text))
            return ChatResponse(contract=contract, raw_response=refusal_text, history=self.history)

        # 3. Retrieval
        retrieval_cfg = self.definition.retrieval
        retrieved_chunks = await self.retriever.retrieve(
            query=user_query,
            client=self.client,
            top_k=retrieval_cfg.top_k,
            hybrid_alpha=retrieval_cfg.hybrid_alpha,
            min_score=retrieval_cfg.min_score,
        )

        citations: list[CitationRef] = []

        # 4. Handle Refusal or Zero-Retrieval
        if not retrieved_chunks and not self.definition.tools:
            refusal_text = "I'm sorry, I can't answer that from the available documents."
            contract = AgentOutputContract(
                answer=refusal_text,
                citations=[],
                confidence=1.0,
                refusal_flag=True,
                tool_calls_made=[],
            )
            self.history.append(Message(role="user", content=user_query))
            self.history.append(Message(role="assistant", content=refusal_text))
            return ChatResponse(contract=contract, raw_response=refusal_text, history=self.history)

        # 5. Tool check: invoke ONLY if query explicitly requires calculation or tool lookup
        tool_context_str = ""
        active_tools = {t.name for t in self.definition.tools}

        if "calculator" in active_tools:
            calc_tool = self.registry.get("calculator")
            math_match = re.search(r"[-+]?\s*[\d\.]+\s*[\+\-\*\/]\s*[\d\.]+", user_query)
            if math_match and calc_tool:
                calc_res = await calc_tool.execute(expression=math_match.group(0))
                if calc_res.success:
                    tool_calls.append("calculator")
                    tool_context_str += f"\n[Calculator Tool Result: {calc_res.output}]"

        # 6. Formulate Prompt with injection-hardened evidence
        context_chunks_str = "\n\n".join(
            f"[Source: {r.chunk.source_file} "
            f"(offset {r.chunk.span_start}-{r.chunk.span_end})]:\n{r.chunk.text}"
            for r in retrieved_chunks
        )
        prompt_values = {
            "agent_system_prompt": self.definition.system_prompt,
            "refusal_policy": self.definition.refusal_policy,
            "context_chunks": context_chunks_str,
            "tool_context": tool_context_str,
        }
        system_prompt = re.sub(
            r"\{\{\s*(\w+)\s*\}\}",
            lambda match: prompt_values[match.group(1)],
            CHAT_SYSTEM_TEMPLATE,
        )

        prompt_messages: list[Message] = [
            Message(role="system", content=system_prompt),
            *self.history[-6:],
            Message(role="user", content=user_query),
        ]

        resp = await self.client.complete(
            prompt_messages,
            model=self.model,
            temperature=0.0,
        )
        self._record_model_response(resp)

        answer_text = resp.content.strip()
        citations = _supporting_citations(answer_text, retrieved_chunks)
        best_dense_score = max(
            (chunk.dense_score for chunk in retrieved_chunks if chunk.dense_score is not None),
            default=None,
        )
        model_refused = bool(_MODEL_REFUSAL_PATTERN.search(answer_text))
        unsupported_low_relevance = (
            best_dense_score is not None
            and best_dense_score <= ABSOLUTE_RELEVANCE_THRESHOLD
            and not citations
            and not tool_calls
        )
        if model_refused or unsupported_low_relevance:
            answer_text = "I'm sorry, I can't answer that from the available documents."
            citations = []
        confidence = 0.95 if citations else 0.5

        contract = AgentOutputContract(
            answer=answer_text,
            citations=citations,
            confidence=confidence,
            refusal_flag=model_refused or unsupported_low_relevance,
            tool_calls_made=tool_calls,
        )

        self.history.append(Message(role="user", content=user_query))
        self.history.append(Message(role="assistant", content=answer_text))

        return ChatResponse(contract=contract, raw_response=answer_text, history=self.history)
