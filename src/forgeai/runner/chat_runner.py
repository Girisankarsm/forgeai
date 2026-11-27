"""Generic Chat Runner — executes conversation loops for ANY AgentDefinition."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from forgeai.core.models import AgentDefinition, CitationRef
from forgeai.llm.base import Message
from forgeai.tools.registry import ToolRegistry, get_default_tool_registry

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


class ChatRunner:
    """Generic chat runner that drives any loaded AgentDefinition."""

    def __init__(
        self,
        definition: AgentDefinition,
        retriever: HybridRetriever,
        client: LLMClient,
        registry: ToolRegistry | None = None,
        model: str = "llama3.1:8b",
    ) -> None:
        self.definition = definition
        self.retriever = retriever
        self.client = client
        self.registry = registry or get_default_tool_registry()
        self.model = model
        self.history: list[Message] = []

    @classmethod
    def from_file(
        cls,
        agent_path: Path,
        retriever: HybridRetriever,
        client: LLMClient,
        model: str = "llama3.1:8b",
    ) -> ChatRunner:
        data = json.loads(agent_path.read_text())
        definition = AgentDefinition.model_validate(data)
        return cls(definition=definition, retriever=retriever, client=client, model=model)

    def reset(self) -> None:
        self.history.clear()

    async def chat(self, user_query: str) -> ChatResponse:
        """Process a user query, execute retrieval + tools, and return typed contract."""
        query_lower = user_query.lower()
        tool_calls: list[str] = []

        # 1. Refusal Check against refusal policy & groundability findings
        refuse_topics = [
            t.topic.lower()
            for t in self.definition.groundability_summary.topics
            if str(t.status).upper() == "UNSUPPORTED"
        ]
        is_refusal = any(t in query_lower for t in refuse_topics)

        # 2. Retrieval
        retrieval_cfg = self.definition.retrieval
        retrieved_chunks = await self.retriever.retrieve(
            query=user_query,
            client=self.client,
            top_k=retrieval_cfg.top_k,
            hybrid_alpha=retrieval_cfg.hybrid_alpha,
            min_score=retrieval_cfg.min_score,
        )

        citations = [r.citation for r in retrieved_chunks]

        # 3. Handle Refusal
        if is_refusal or (not retrieved_chunks and not self.definition.tools):
            refusal_text = (
                f"I cannot answer questions regarding unsupported topics according to my policy: "
                f"{self.definition.refusal_policy}"
            )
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

        # 4. Tool check (e.g., calculator or csv lookup if attached)
        tool_context_str = ""
        active_tools = {t.name for t in self.definition.tools}

        if "calculator" in active_tools:
            import re

            calc_tool = self.registry.get("calculator")
            # If query contains explicit arithmetic expressions like "4 * 12"
            math_match = re.search(r"[-+]?\s*[\d\.]+\s*[\+\-\*\/]\s*[\d\.]+", user_query)
            if math_match and calc_tool:
                calc_res = await calc_tool.execute(expression=math_match.group(0))
                if calc_res.success:
                    tool_calls.append("calculator")
                    tool_context_str += f"\n[Calculator Tool Result: {calc_res.output}]"

        # 5. Formulate Prompt
        context_chunks_str = "\n\n".join(
            f"[{c.source_file} (score={r.score:.2f})]:\n{c.text}"
            for r, c in zip(retrieved_chunks, [r.chunk for r in retrieved_chunks], strict=False)
        )

        prompt_messages: list[Message] = [
            Message(
                role="system",
                content=(
                    f"{self.definition.system_prompt}\n\n"
                    f"Refusal Policy: {self.definition.refusal_policy}\n\n"
                    "Evidence Chunks from Repository:\n"
                    f"{context_chunks_str}\n"
                    f"{tool_context_str}\n"
                    "Provide your final answer adhering strictly to the evidence provided."
                ),
            ),
            *self.history[-6:],  # Retain recent conversation memory
            Message(role="user", content=user_query),
        ]

        resp = await self.client.complete(
            prompt_messages,
            model=self.model,
            temperature=0.0,
        )

        answer_text = resp.content.strip()
        confidence = 0.95 if retrieved_chunks else 0.5

        contract = AgentOutputContract(
            answer=answer_text,
            citations=citations,
            confidence=confidence,
            refusal_flag=False,
            tool_calls_made=tool_calls,
        )

        self.history.append(Message(role="user", content=user_query))
        self.history.append(Message(role="assistant", content=answer_text))

        return ChatResponse(contract=contract, raw_response=answer_text, history=self.history)
