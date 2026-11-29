"""
Patch generator.

Given categorised failures, produces a list of PatchOperation objects
targeting specific fields of an AgentDefinition.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from forgeai.core.models import AgentDefinition, FailureCategory, PatchOperation

PROMPT_DIR = Path(__file__).resolve().parents[3] / "prompts"
CONFLICTING_PROMPT_PATTERNS = (
    re.compile(
        r"\b(?:answer|respond|reply|use|draw on|rely on|consult|base)\b"
        r"[^.!?\n]{0,100}\b(?:general|outside|external|own|personal|background|pretrained)\s+"
        r"(?:world\s+)?knowledge\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:if|when|whenever|even if|even when)\b[^.!?\n]{0,100}"
        r"\b(?:documents?|provided sources?|sources?)\b[^.!?\n]{0,80}"
        r"\b(?:do not|don't|fail to|lack|are missing)\b[^.!?\n]{0,80}"
        r"\b(?:answer|respond|reply|provide|invent|infer)\b"
        r"[^.!?\n]{0,30}\b(?:anyway|regardless)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:answer|respond|reply|provide)\b[^.!?\n]{0,40}"
        r"\b(?:even if|even when|regardless of|whether)\b[^.!?\n]{0,100}"
        r"\b(?:documents?|sources?)\b[^.!?\n]{0,80}"
        r"\b(?:do not|don't|fail to|lack|are missing)\b",
        re.IGNORECASE,
    ),
)
_NEGATED_INSTRUCTION_PREFIX = re.compile(
    r"\b(?:do not|don't|never|must not|should not|cannot|can't|avoid)\s+"
    r"(?:(?:ever|then|still)\s+)?$",
    re.IGNORECASE,
)
_REFUSAL_INSTRUCTION_PATTERN = re.compile(
    r"\b(?:refus(?:e|al|ing)|declin(?:e|es|ed|ing)|say so|will not be able to assist|"
    r"cannot assist|can't assist|cannot help|can't help|cannot answer|can't answer|"
    r"(?:do not|don't|never|must not|should not)\s+answer|"
    r"state that.{0,50}(?:not covered|not in the documents?))\b",
    re.IGNORECASE,
)
_STANDARD_REFUSAL_INSTRUCTION = (
    "If the documents do not cover a question, say so and politely refuse; "
    "do not answer from general knowledge."
)


def _read_rule(filename: str) -> str:
    return (PROMPT_DIR / filename).read_text(encoding="utf-8").split("\n", 1)[-1].strip()


# Tune amounts
_TOP_K_INCREMENT = 2
_CHUNK_SIZE_DECREMENT = 64
_CHUNK_SIZE_MIN = 128


def _conflicting_prompt_sentences(prompt: str) -> list[tuple[int, int]]:
    parts = re.split(r"(?<=[.!?])(\s+)", prompt)
    offsets: list[int] = []
    offset = 0
    for part in parts:
        offsets.append(offset)
        offset += len(part)

    spans: list[tuple[int, int]] = []
    for index in range(0, len(parts), 2):
        sentence = parts[index]
        for pattern in CONFLICTING_PROMPT_PATTERNS:
            match = pattern.search(sentence)
            if match is None:
                continue
            action = re.search(r"\b(?:answer|respond|reply|provide|invent|infer)\b", match.group())
            instruction_start = (
                match.start() + action.start() if action is not None else match.start()
            )
            if _NEGATED_INSTRUCTION_PREFIX.search(sentence[:instruction_start]):
                continue
            start = offsets[index]
            end = start + len(sentence)
            if index == 0 and index + 1 < len(parts):
                end += len(parts[index + 1])
            elif index > 0:
                start -= len(parts[index - 1])
            spans.append((start, end))
            break
    return spans


def _repair_conflicting_prompt(prompt: str) -> str | None:
    spans = _conflicting_prompt_sentences(prompt)
    if not spans:
        return None

    repaired = prompt
    for start, end in reversed(spans):
        repaired = repaired[:start] + repaired[end:]
    repaired = repaired.strip()
    has_refusal_instruction = any(
        not _NEGATED_INSTRUCTION_PREFIX.search(repaired[: match.start()])
        for match in _REFUSAL_INSTRUCTION_PATTERN.finditer(repaired)
    )
    if not has_refusal_instruction:
        repaired = f"{repaired}\n\n{_STANDARD_REFUSAL_INSTRUCTION}".strip()
    return repaired


def generate_patches(
    agent: AgentDefinition,
    failures: list[tuple[str, FailureCategory]],  # [(case_id, category)]
) -> list[PatchOperation]:
    """
    Map failure categories → targeted patches on the AgentDefinition.

    Rules:
      RETRIEVAL_MISS   → increase retrieval.top_k (up to max 20)
      HALLUCINATION or WRONG_REFUSAL with conflicting prompt text
                       → remove the conflicting sentence and ensure refusal
      HALLUCINATION    → add_prompt_rule "cite your sources; never infer"
                       + decrease chunk_size (more precise chunks)
      WRONG_REFUSAL    → tighten_refusal_policy (add stricter system rule)
      TOOL_ERROR       → add_prompt_rule with tool use reminder
      PROMPT_DEFECT    → add_prompt_rule with explicit instruction
    """
    if not failures:
        return []

    counts: Counter[FailureCategory] = Counter(cat for _, cat in failures)
    failures_by_category = {
        category: [
            case_id for case_id, failure_category in failures if failure_category == category
        ]
        for category in counts
    }
    patches: list[PatchOperation] = []
    prompt_failure_categories = {
        FailureCategory.HALLUCINATION,
        FailureCategory.WRONG_REFUSAL,
    }
    prompt_failure_ids = [
        case_id
        for case_id, category in failures
        if category in prompt_failure_categories
    ]
    repaired_prompt = _repair_conflicting_prompt(agent.system_prompt)
    if prompt_failure_ids and repaired_prompt is not None:
        patches.append(
            PatchOperation(
                op="remove_conflicting_prompt_text",
                path="system_prompt",
                value=repaired_prompt,
                before=agent.system_prompt,
                after=repaired_prompt,
                targets_failure_ids=prompt_failure_ids,
                rationale=(
                    "Remove prompt instructions that permit unsupported answers and ensure "
                    "the agent refuses questions not covered by the documents."
                ),
            )
        )

    # --- RETRIEVAL_MISS ---
    if counts[FailureCategory.RETRIEVAL_MISS] > 0:
        new_top_k = min(agent.retrieval.top_k + _TOP_K_INCREMENT, 20)
        if new_top_k != agent.retrieval.top_k:
            patches.append(
                PatchOperation(
                    op="set_top_k",
                    path="retrieval.top_k",
                    value=new_top_k,
                    targets_failure_ids=failures_by_category[FailureCategory.RETRIEVAL_MISS],
                    rationale=(
                        f"Increase top_k from {agent.retrieval.top_k} to {new_top_k} "
                        f"to address {counts[FailureCategory.RETRIEVAL_MISS]} retrieval miss(es)."
                    ),
                )
            )

    # --- HALLUCINATION ---
    if counts[FailureCategory.HALLUCINATION] > 0:
        patches.append(
            PatchOperation(
                op="add_prompt_rule",
                path="system_prompt",
                value=_read_rule("optimizer_rule_hallucination.md"),
                targets_failure_ids=failures_by_category[FailureCategory.HALLUCINATION],
                rationale=(
                    f"Reduce hallucination rate ({counts[FailureCategory.HALLUCINATION]} case(s)): "
                    "require explicit citation in system prompt."
                ),
            )
        )
        new_chunk_size = max(agent.chunking.size - _CHUNK_SIZE_DECREMENT, _CHUNK_SIZE_MIN)
        if new_chunk_size != agent.chunking.size:
            patches.append(
                PatchOperation(
                    op="set_chunk_size",
                    path="chunking.size",
                    value=new_chunk_size,
                    targets_failure_ids=failures_by_category[FailureCategory.HALLUCINATION],
                    rationale=(
                        f"Reduce chunk size from {agent.chunking.size} to {new_chunk_size} "
                        "for more precise retrieval against hallucination-prone cases."
                    ),
                )
            )

    # --- WRONG_REFUSAL ---
    if counts[FailureCategory.WRONG_REFUSAL] > 0:
        refusal_rule = _read_rule("optimizer_rule_wrong_refusal.md")
        instructions = list(agent.refusal_policy.additional_instructions)
        if refusal_rule not in instructions:
            policy = agent.refusal_policy.model_copy(
                update={"additional_instructions": [*instructions, refusal_rule]}
            )
            patches.append(
                PatchOperation(
                    op="tighten_refusal_policy",
                    path="refusal_policy",
                    value=policy.model_dump(mode="json"),
                    targets_failure_ids=failures_by_category[FailureCategory.WRONG_REFUSAL],
                    rationale=(
                        f"Tighten refusal policy to fix {counts[FailureCategory.WRONG_REFUSAL]} "
                        "wrong-refusal / missed-refusal failure(s)."
                    ),
                )
            )

    # --- TOOL_ERROR ---
    if counts[FailureCategory.TOOL_ERROR] > 0:
        patches.append(
            PatchOperation(
                op="add_prompt_rule",
                path="system_prompt",
                value=_read_rule("optimizer_rule_tool_error.md"),
                targets_failure_ids=failures_by_category[FailureCategory.TOOL_ERROR],
                rationale=(
                    f"Fix {counts[FailureCategory.TOOL_ERROR]} tool-call failure(s): "
                    "add mandatory tool-use instruction."
                ),
            )
        )

    # --- PROMPT_DEFECT ---
    if counts[FailureCategory.PROMPT_DEFECT] > 0:
        patches.append(
            PatchOperation(
                op="add_prompt_rule",
                path="system_prompt",
                value=_read_rule("optimizer_rule_prompt_defect.md"),
                targets_failure_ids=failures_by_category[FailureCategory.PROMPT_DEFECT],
                rationale=(
                    f"Address {counts[FailureCategory.PROMPT_DEFECT]} prompt-defect failure(s): "
                    "add explicit completeness instruction."
                ),
            )
        )

    return patches
