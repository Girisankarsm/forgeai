"""
Critic + Optimizer loop.

Runs up to MAX_ITERATIONS of:
  1. Judge all cases
  2. Classify failures
  3. Generate patches
  4. Apply patches → new AgentDefinition
  5. If score regresses → rollback, stop
  6. Persist changelog entry

Stops early when score >= target_score or no failures remain.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Sequence

from forgeai.core.models import (
    AgentDefinition,
    ChangeLogEntry,
    FailureCategory,
)
from forgeai.judge.judge_stage import run_judge
from forgeai.judge.types import JudgeCaseInput, JudgeCitation
from forgeai.llm.base import LLMClient
from forgeai.optimizer.applicator import apply_patches
from forgeai.optimizer.classifier import classify_failure
from forgeai.optimizer.patcher import generate_patches

log = logging.getLogger(__name__)

MAX_ITERATIONS = 3
TARGET_SCORE = 0.85


async def run_optimizer(
    agent: AgentDefinition,
    cases: Sequence[JudgeCaseInput],
    citations_per_case: dict[str, list[JudgeCitation]],
    llm: LLMClient,
    *,
    output_dir: Path,
    use_llm_rubric: bool = False,
    max_iterations: int = MAX_ITERATIONS,
    target_score: float = TARGET_SCORE,
) -> tuple[AgentDefinition, list[ChangeLogEntry]]:
    """
    Run the critic-optimizer loop.

    Returns:
        (best_agent, changelog)
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    changelog: list[ChangeLogEntry] = []
    current_agent = agent
    best_agent = agent
    best_score: float = 0.0

    for iteration in range(1, max_iterations + 1):
        log.info("Optimizer iteration %d/%d", iteration, max_iterations)

        # 1. Judge
        outputs, _calib = await run_judge(
            cases=cases,
            citations_per_case=citations_per_case,
            llm=llm,
            output_dir=output_dir / f"iter_{iteration}",
            use_llm_rubric=use_llm_rubric,
        )

        scores = [o.final_score for o in outputs]
        mean_score = sum(scores) / len(scores) if scores else 0.0
        log.info(
            "Iteration %d mean score: %.3f (best so far: %.3f)",
            iteration, mean_score, best_score,
        )

        # 2. Classify failures
        failing = [o for o in outputs if o.final_score < 0.70]
        categorised: list[tuple[str, FailureCategory]] = [
            (o.case_id, classify_failure(o)) for o in failing
        ]

        # 3. Generate patches
        patches = generate_patches(current_agent, categorised)

        # 4. Build changelog entry — initially marked kept=True
        entry = ChangeLogEntry(
            iteration=iteration,
            score_before=round(best_score, 4),
            score_after=round(mean_score, 4),
            patches=patches,
            kept=True,
            per_category_delta={
                cat.value: sum(1 for _, c in categorised if c == cat)
                for cat in FailureCategory
                if any(c == cat for _, c in categorised)
            },
            failure_ids_addressed=[cid for cid, _ in categorised],
        )

        # 5. Rollback guard: if score regressed, discard patches
        if iteration > 1 and mean_score < best_score - 0.01:
            log.warning(
                "Score regressed %.3f → %.3f at iteration %d — rolling back.",
                best_score, mean_score, iteration,
            )
            entry.kept = False
            entry.rollback_reason = (
                f"Regression: {best_score:.4f} → {mean_score:.4f}"
            )
            changelog.append(entry)
            # Restore best agent
            current_agent = best_agent
            break

        # Score improved or held — accept
        best_score = mean_score
        best_agent = current_agent
        changelog.append(entry)

        # 6. Apply patches if any
        if patches:
            current_agent = apply_patches(current_agent, patches)
            log.info("Applied %d patch(es)", len(patches))
        else:
            log.info("No patches generated — stopping early.")
            break

        # 7. Early exit if target reached
        if mean_score >= target_score:
            log.info("Target score %.2f reached — stopping.", target_score)
            break

    # Persist changelog
    changelog_path = output_dir / "optimizer_changelog.json"
    changelog_path.write_text(
        json.dumps([_entry_to_dict(e) for e in changelog], indent=2)
    )
    log.info("Optimizer changelog → %s", changelog_path)

    # Persist final agent
    agent_path = output_dir / f"agent_v{current_agent.iteration}.json"
    agent_path.write_text(current_agent.model_dump_json(indent=2))
    log.info("Optimised agent → %s", agent_path)

    return current_agent, changelog


def _entry_to_dict(entry: ChangeLogEntry) -> dict:
    d = entry.model_dump()
    d["patches"] = [p.model_dump() for p in entry.patches]
    return d
