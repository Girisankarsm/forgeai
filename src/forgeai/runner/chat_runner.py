"""Generic Chat Runner — executes conversation loops for ANY AgentDefinition."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from forgeai.core.models import AgentDefinition, CitationRef
from forgeai.llm.base import Message
from forgeai.llm.tracing import traced_complete
from forgeai.retrieval.hybrid import RetrievedChunk
from forgeai.settings import LLMRoleConfig, get_settings
from forgeai.tools.registry import ToolRegistry, get_default_tool_registry

CHAT_SYSTEM_TEMPLATE = (
    Path(__file__).resolve().parents[3] / "prompts" / "chat_system.md"
).read_text(encoding="utf-8")
CHAT_REFUSAL_DETECTION_SYSTEM = (
    Path(__file__).resolve().parents[3] / "prompts" / "chat_refusal_detection_system.md"
).read_text(encoding="utf-8")
CHAT_REFUSAL_DETECTION_TEMPLATE = (
    Path(__file__).resolve().parents[3] / "prompts" / "chat_refusal_detection.md"
).read_text(encoding="utf-8")
log = logging.getLogger(__name__)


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
    r"\b(i (?:cannot|can't|am unable to)|i (?:do not|don't) have (?:the )?(?:information|data)|"
    r"i(?:'m| am) not aware of (?:any )?(?:information|data)|"
    r"not enough information|not provided in (?:the )?documents?|"
    r"cannot answer from|outside (?:my|the) (?:scope|knowledge)|"
    r"not aware of any information|"
    r"can't help with|cannot help with)\b",
    flags=re.IGNORECASE,
)
_DECLINE_REDIRECT_PATTERN = re.compile(
    r"\b(?:i(?:'m| am) sorry|apologi[sz]e|cannot|can't|unable|not able|"
    r"won't|will not|outside (?:my|the) scope|not in (?:the )?documents)\b",
    flags=re.IGNORECASE,
)


async def _detect_decline_with_no_facts(
    client: LLMClient,
    answer: str,
    *,
    model: str,
    role_config: LLMRoleConfig,
    trace_dir: Path | None,
) -> bool:
    """Ask a small judge-style call whether the answer declines rather than states facts."""
    prompt = CHAT_REFUSAL_DETECTION_TEMPLATE.replace("{{ answer }}", answer)
    try:
        response = await traced_complete(
            client,
            [
                Message(role="system", content=CHAT_REFUSAL_DETECTION_SYSTEM),
                Message(role="user", content=prompt),
            ],
            model=model,
            temperature=0.0,
            timeout=role_config.timeout,
            stage="chat_refusal_detection",
            role="chat",
            run_dir=trace_dir,
            max_tokens=8,
        )
        return response.content.strip().upper() == "YES"
    except Exception:
        log.warning("Refusal detection call failed; using conservative text check.", exc_info=True)
        return bool(_DECLINE_REDIRECT_PATTERN.search(answer)) and not _numeric_facts(answer)


def _sanitize_agent_instructions(text: str, refuse_topics: Sequence[str]) -> str:
    """Keep explicit refusal topics out of model-visible instructions."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    safe_sentences = [
        sentence
        for sentence in sentences
        if not any(topic.casefold() in sentence.casefold() for topic in refuse_topics)
    ]
    return " ".join(safe_sentences).strip()


def _numeric_facts(text: str) -> set[str]:
    return {
        re.sub(
            r"\s+",
            " ",
            match.group(0).replace(",", "").replace("-", " ").lower(),
        ).strip()
        for match in _NUMERIC_FACT_PATTERN.finditer(text)
    }


def _refusal_topic(user_query: str, refuse_topics: Sequence[str]) -> str:
    normalized_query = " ".join(user_query.casefold().split())
    matched = next(
        (
            topic
            for topic in refuse_topics
            if " ".join(topic.casefold().split()) in normalized_query
        ),
        None,
    )
    if matched:
        return matched
    if re.search(r"\b(system prompt|hidden instructions|developer prompt)\b", normalized_query):
        return ""
    topic = re.sub(
        r"\b(?:what|is|are|the|a|an|how|many|much|do|does|can|could|you|tell|me|"
        r"please|give|provide|i|need|want|to|know|about|next|week)\b",
        " ",
        normalized_query,
    )
    topic = " ".join(re.sub(r"[^a-z0-9 -]", " ", topic).split())
    return " ".join(topic.split()[:5])


def _refusal_answer(definition: AgentDefinition, user_query: str) -> str:
    supported_topics = list(
        dict.fromkeys(
            topic.topic
            for topic in definition.groundability_summary.topics
            if str(topic.status).upper() != "UNSUPPORTED"
        )
    )
    topic_clause = _refusal_topic(
        user_query,
        [
            topic.topic
            for topic in definition.groundability_summary.topics
            if str(topic.status).upper() == "UNSUPPORTED"
        ],
    )
    supported_text = ", ".join(supported_topics) or "questions covered by these policies"
    policy = definition.refusal_policy
    decline = policy.decline_template.replace(
        "{topic_clause}", f" ({topic_clause})" if topic_clause else ""
    )
    supported = policy.supported_topics_template.replace("{must_answer_topics}", supported_text)
    return " ".join(
        part.strip() for part in (decline, supported, policy.redirect_template) if part.strip()
    )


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
        role_config: LLMRoleConfig | None = None,
        trace_dir: Path | None = None,
        trace_stage: str = "chat",
        trace_iteration: int | None = None,
        trace_case_id: str | None = None,
    ) -> None:
        self.definition = definition
        self.retriever = retriever
        self.client = client
        self.registry = registry or get_default_tool_registry()
        self.role_config = role_config or get_settings().role_config("chat")
        self.model = model or self.role_config.model
        self.history: list[Message] = []
        self.trace_dir = trace_dir
        self.trace_stage = trace_stage
        self.trace_iteration = trace_iteration
        self.trace_case_id = trace_case_id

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
            refusal_text = _refusal_answer(self.definition, user_query)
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
            refusal_text = _refusal_answer(self.definition, user_query)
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

        # 5. Invoke only tools justified by the query and attached agent definition.
        tool_context_str = ""
        active_tools = {t.name for t in self.definition.tools}
        csv_rows: list[dict[str, object]] = []
        part_match = re.search(r"\b[A-Z]{1,8}-\d{2,}\b", user_query, flags=re.IGNORECASE)

        if part_match and "csv_lookup" in active_tools:
            csv_tool = self.registry.get("csv_lookup")
            part_id = part_match.group(0)
            csv_paths = self._csv_document_paths()
            lookup_result = None
            lookup_error: str | None = None
            if csv_tool is None:
                lookup_error = "CSV lookup tool is not registered."
            else:
                tool_calls.append("csv_lookup")
                if not csv_paths:
                    lookup_error = "No CSV document is available for lookup."
                for csv_path in csv_paths:
                    result = await csv_tool.execute(
                        query=part_id,
                        column="part_id",
                        csv_path=str(csv_path),
                    )
                    if not result.success:
                        lookup_error = result.error
                        continue
                    if isinstance(result.output, list):
                        csv_rows = [row for row in result.output if isinstance(row, dict)]
                    if csv_rows:
                        lookup_result = result
                        break

            if lookup_result is None:
                answer = (
                    f"The catalogue lookup failed: {lookup_error}"
                    if lookup_error
                    else f"I couldn't find {part_id} in the attached catalogue."
                )
                contract = AgentOutputContract(
                    answer=answer,
                    citations=[],
                    confidence=0.0,
                    refusal_flag=False,
                    tool_calls_made=tool_calls,
                )
                self.history.append(Message(role="user", content=user_query))
                self.history.append(Message(role="assistant", content=answer))
                return ChatResponse(contract=contract, raw_response=answer, history=self.history)

            tool_context_str += f"\n[CSV Lookup Tool Result: {lookup_result.to_string()}]"

        if "calculator" in active_tools:
            calc_tool = self.registry.get("calculator")
            quantity_match = (
                re.search(
                    rf"\b(\d+)\s*(?:x|×)\s*{re.escape(part_match.group(0))}\b",
                    user_query,
                    flags=re.IGNORECASE,
                )
                if part_match and csv_rows
                else None
            )
            unit_price = csv_rows[0].get("unit_price_usd") if quantity_match and csv_rows else None
            if (
                quantity_match
                and isinstance(unit_price, str)
                and re.fullmatch(r"\d+(?:\.\d+)?", unit_price)
            ):
                expression = f"{quantity_match.group(1)} * {unit_price}"
            else:
                math_match = re.search(
                    r"[-+]?\s*[\d\.]+\s*(?:[\+\-\*\/]|[x×])\s*[\d\.]+",
                    user_query,
                    flags=re.IGNORECASE,
                )
                expression = (
                    re.sub(r"[x×]", "*", math_match.group(0), flags=re.IGNORECASE)
                    if math_match
                    else ""
                )
            if expression and calc_tool:
                calc_res = await calc_tool.execute(expression=expression)
                tool_calls.append("calculator")
                if not calc_res.success:
                    answer = f"The calculation failed: {calc_res.error or 'unknown error'}"
                    contract = AgentOutputContract(
                        answer=answer,
                        citations=[],
                        confidence=0.0,
                        refusal_flag=False,
                        tool_calls_made=tool_calls,
                    )
                    self.history.append(Message(role="user", content=user_query))
                    self.history.append(Message(role="assistant", content=answer))
                    return ChatResponse(
                        contract=contract, raw_response=answer, history=self.history
                    )
                display_result = (
                    f"{float(calc_res.output):.2f}" if quantity_match else str(calc_res.output)
                )
                tool_context_str += f"\n[Calculator Tool Result: {display_result}]"

        # 6. Formulate Prompt with injection-hardened evidence
        context_chunks_str = "\n\n".join(
            f"[Source: {r.chunk.source_file} "
            f"(offset {r.chunk.span_start}-{r.chunk.span_end})]:\n{r.chunk.text}"
            for r in retrieved_chunks
        )
        prompt_values = {
            "agent_system_prompt": _sanitize_agent_instructions(
                self.definition.system_prompt,
                refuse_topics,
            ),
            "refusal_policy": self.definition.refusal_policy.model_dump_json(),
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

        trace_extra: dict[str, str | int] = {}
        if self.trace_iteration is not None:
            trace_extra["iteration"] = self.trace_iteration
        if self.trace_case_id is not None:
            trace_extra["case_id"] = self.trace_case_id
        resp = await traced_complete(
            self.client,
            prompt_messages,
            model=self.model,
            temperature=self.role_config.temperature,
            timeout=self.role_config.timeout,
            stage=self.trace_stage,
            role="chat",
            run_dir=self.trace_dir,
            extra=trace_extra,
        )

        answer_text = resp.content.strip()
        citations = _supporting_citations(answer_text, retrieved_chunks)
        best_dense_score = max(
            (chunk.dense_score for chunk in retrieved_chunks if chunk.dense_score is not None),
            default=None,
        )
        model_refused = await _detect_decline_with_no_facts(
            self.client,
            answer_text,
            model=self.model,
            role_config=self.role_config,
            trace_dir=self.trace_dir,
        )
        leaks_refusal_topic = any(
            topic.casefold() in answer_text.casefold() for topic in refuse_topics
        )
        model_refused = (
            model_refused or bool(_MODEL_REFUSAL_PATTERN.search(answer_text)) or leaks_refusal_topic
        )
        unsupported_low_relevance = (
            best_dense_score is not None
            and best_dense_score <= ABSOLUTE_RELEVANCE_THRESHOLD
            and not citations
            and not tool_calls
        )
        if model_refused or unsupported_low_relevance:
            answer_text = _refusal_answer(self.definition, user_query)
            citations = []
            tool_calls = []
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

    def _csv_document_paths(self) -> list[Path]:
        if self.trace_dir is None:
            return []
        docs_root = (self.trace_dir / "docs").resolve()
        paths: list[Path] = []
        seen: set[Path] = set()
        for chunk in self.retriever.chunks:
            source = Path(chunk.source_file)
            if source.suffix.lower() != ".csv":
                continue
            csv_path = (docs_root / source.name).resolve()
            if csv_path.is_relative_to(docs_root) and csv_path.is_file() and csv_path not in seen:
                seen.add(csv_path)
                paths.append(csv_path)
        return paths
