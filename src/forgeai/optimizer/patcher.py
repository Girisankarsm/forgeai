"""
Patch generator.

Given categorised failures, produces a list of PatchOperation objects
targeting specific fields of an AgentDefinition.
"""

from __future__ import annotations

from collections import Counter

from forgeai.core.models import AgentDefinition, FailureCategory, PatchOperation

# Tune amounts
_TOP_K_INCREMENT = 2
_CHUNK_SIZE_DECREMENT = 64
_CHUNK_SIZE_MIN = 128


def generate_patches(
    agent: AgentDefinition,
    failures: list[tuple[str, FailureCategory]],  # [(case_id, category)]
) -> list[PatchOperation]:
    """
    Map failure categories → targeted patches on the AgentDefinition.

    Rules:
      RETRIEVAL_MISS   → increase retrieval.top_k (up to max 20)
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
                value=(
                    "Always cite your sources. Never assert facts not found in the retrieved "
                    "documents."
                ),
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
        patches.append(
            PatchOperation(
                op="tighten_refusal_policy",
                path="refusal_policy",
                value=(
                    agent.refusal_policy
                    + " Additionally: refuse any query that does not map directly to a supported "
                    "topic."
                ).strip(),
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
                value=(
                    "When the question requires a calculation or current date, "
                    "you MUST invoke the appropriate tool before answering."
                ),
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
                value=(
                    "Answer the question directly and completely using ONLY information "
                    "from the retrieved documents. Do not rephrase or summarise inaccurately."
                ),
                targets_failure_ids=failures_by_category[FailureCategory.PROMPT_DEFECT],
                rationale=(
                    f"Address {counts[FailureCategory.PROMPT_DEFECT]} prompt-defect failure(s): "
                    "add explicit completeness instruction."
                ),
            )
        )

    return patches
