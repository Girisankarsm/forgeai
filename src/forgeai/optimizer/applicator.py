"""
Patch applicator.

Applies a list of PatchOperation objects to an AgentDefinition,
returning a new (frozen) AgentDefinition with incremented iteration counter.
"""

from __future__ import annotations

import logging

from forgeai.core.models import AgentDefinition, PatchOperation

log = logging.getLogger(__name__)


def apply_patches(
    agent: AgentDefinition,
    patches: list[PatchOperation],
) -> AgentDefinition:
    """
    Apply patches to agent, returning a new frozen AgentDefinition.

    Rules:
    - add_prompt_rule: appends the rule to system_prompt (deduplicated)
    - remove_conflicting_prompt_text: replaces the exact prior prompt with its targeted edit
    - set_top_k:       sets retrieval.top_k
    - set_chunk_size:  sets chunking.size
    - tighten_refusal_policy: sets refusal_policy
    - Unknown ops are logged and skipped.
    """
    # Unfreeze into a mutable dict for surgery
    data = agent.model_dump()

    for patch in patches:
        op = patch.op
        val = patch.value

        if op == "set_top_k":
            data["retrieval"]["top_k"] = int(val)
            log.info("Patch set_top_k → %s", val)

        elif op == "set_chunk_size":
            data["chunking"]["size"] = int(val)
            log.info("Patch set_chunk_size → %s", val)

        elif op == "add_prompt_rule":
            existing: str = data.get("system_prompt", "")
            rule: str = str(val).strip()
            if rule not in existing:
                data["system_prompt"] = (existing.rstrip() + "\n\n" + rule).strip()
                log.info("Patch add_prompt_rule: appended rule")
            else:
                log.debug("Patch add_prompt_rule: rule already present, skipping")

        elif op == "remove_conflicting_prompt_text":
            prompt_before: str = data.get("system_prompt", "")
            if patch.before is None or patch.after is None:
                raise ValueError("remove_conflicting_prompt_text requires before and after text.")
            if prompt_before != patch.before:
                raise ValueError(
                    "remove_conflicting_prompt_text does not match the current prompt."
                )
            data["system_prompt"] = patch.after
            log.info(
                "Patch %s path=%s before=%r after=%r targets_failure_ids=%s rationale=%s",
                op,
                patch.path,
                patch.before,
                patch.after,
                patch.targets_failure_ids,
                patch.rationale,
            )

        elif op == "tighten_refusal_policy":
            data["refusal_policy"] = val
            log.info("Patch tighten_refusal_policy")

        else:
            log.warning("Unknown patch op '%s' — skipped", op)

    # Increment iteration
    data["iteration"] = data.get("iteration", 0) + 1

    return AgentDefinition(**data)
