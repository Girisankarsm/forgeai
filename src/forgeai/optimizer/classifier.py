"""
Failure classifier.

Inspects a list of JudgeCaseOutput + its deterministic checks to categorise
why a case failed: retrieval miss, prompt defect, hallucination, wrong refusal,
tool error.
"""
from __future__ import annotations

from forgeai.core.models import FailureCategory
from forgeai.judge.types import JudgeCaseOutput


def classify_failure(output: JudgeCaseOutput) -> FailureCategory:
    """
    Map check scores to the most likely failure category.

    Decision tree (in priority order):
    1. refusal_correctness failed → WRONG_REFUSAL
    2. tool_call_correctness failed → TOOL_ERROR
    3. citation_grounding failed → RETRIEVAL_MISS
    4. key_fact_match failed → distinguishes HALLUCINATION vs PROMPT_DEFECT
       - If citation grounding was OK (agent retrieved something) but facts wrong
         → HALLUCINATION
       - Otherwise → PROMPT_DEFECT
    5. default → OTHER
    """
    checks_by_name = {c["name"]: c for c in output.checks}

    def _failed(name: str) -> bool:
        return not checks_by_name.get(name, {}).get("passed", True)

    def _score(name: str) -> float:
        return checks_by_name.get(name, {}).get("score", 1.0)

    if _failed("refusal_correctness"):
        return FailureCategory.WRONG_REFUSAL

    if _failed("tool_call_correctness"):
        return FailureCategory.TOOL_ERROR

    if _failed("citation_grounding"):
        return FailureCategory.RETRIEVAL_MISS

    if _failed("key_fact_match"):
        # agent retrieved chunks (citation grounding OK) but got facts wrong → hallucination
        if _score("citation_grounding") >= 1.0:
            return FailureCategory.HALLUCINATION
        return FailureCategory.PROMPT_DEFECT

    return FailureCategory.OTHER
