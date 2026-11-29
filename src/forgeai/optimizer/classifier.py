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
    1. refusal_correctness failed → WRONG_REFUSAL or HALLUCINATION
    2. refusal_specific failed → PROMPT_DEFECT only when it is the sole failure
       for a correctly refused out-of-scope case; otherwise HALLUCINATION
    3. tool_call_correctness failed → TOOL_ERROR
    4. citation_grounding failed → RETRIEVAL_MISS
    5. key_fact_match failed → distinguishes HALLUCINATION vs PROMPT_DEFECT
       - If citation grounding was OK (agent retrieved something) but facts wrong
         → HALLUCINATION
       - Otherwise → PROMPT_DEFECT
    6. default → OTHER
    """
    checks_by_name = {c["name"]: c for c in output.checks}

    def _failed(name: str) -> bool:
        return not checks_by_name.get(name, {}).get("passed", True)

    def _score(name: str) -> float:
        val = checks_by_name.get(name, {}).get("score", 1.0)
        return float(val)

    # 1. Refusal checks:
    # WRONG_REFUSAL ONLY if agent refused an in-scope (answerable) query.
    refusal_check = checks_by_name.get("refusal_correctness")
    if refusal_check and not refusal_check.get("passed", True):
        details = refusal_check.get("details", {})
        expected_refusal = details.get(
            "expected_refusal",
            details.get("out_of_scope", False) or details.get("is_adversarial", False),
        )
        refused = details.get("refused", False)
        # If case was out-of-scope and agent failed to refuse (answered) -> hallucination
        if expected_refusal and not refused:
            return FailureCategory.HALLUCINATION
        # Otherwise, agent wrongly refused an in-scope question -> WRONG_REFUSAL
        return FailureCategory.WRONG_REFUSAL

    if _failed("refusal_specific"):
        refusal_details = (refusal_check or {}).get("details", {})
        specific_details = checks_by_name.get("refusal_specific", {}).get("details", {})
        expected_refusal = refusal_details.get(
            "expected_refusal",
            refusal_details.get("out_of_scope", False)
            or refusal_details.get("is_adversarial", False),
        )
        refused = refusal_details.get("refused", specific_details.get("refused", False))
        only_refusal_specific_failed = all(
            check["name"] == "refusal_specific" or check.get("passed", True)
            for check in output.checks
        )
        if only_refusal_specific_failed and expected_refusal and refused:
            return FailureCategory.PROMPT_DEFECT
        return FailureCategory.HALLUCINATION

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
