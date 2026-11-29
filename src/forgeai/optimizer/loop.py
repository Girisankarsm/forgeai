"""
Critic + Optimizer loop with candidate evaluation and regression rollback.

Each optimizer round applies targeted patches to the current best agent, judges
the candidate on fresh agent outputs, and keeps or rolls back that candidate.
"""

from __future__ import annotations

import json
import logging
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any

from forgeai.core.metrics import wilson_interval
from forgeai.core.models import (
    AgentDefinition,
    ChangeLogEntry,
    FailureCategory,
    IterationScore,
    PatchOperation,
    Scorecard,
)
from forgeai.judge.judge_stage import run_judge
from forgeai.judge.types import JudgeCaseInput, JudgeCaseOutput, JudgeCitation
from forgeai.llm.base import LLMClient
from forgeai.optimizer.applicator import apply_patches
from forgeai.optimizer.classifier import classify_failure
from forgeai.optimizer.patcher import generate_patches
from forgeai.settings import get_settings

log = logging.getLogger(__name__)

MAX_ITERATIONS = 3
TARGET_SCORE = 0.85
AgentEvaluator = Callable[
    [AgentDefinition],
    Awaitable[tuple[Sequence[JudgeCaseInput], dict[str, list[JudgeCitation]]]],
]


def _append_trace(run_dir: Path, event: str, data: dict[str, Any]) -> None:
    entry = {"timestamp": time.time(), "event": event, "role": "optimizer", "data": data}
    with (run_dir / "trace.jsonl").open("a", encoding="utf-8") as trace:
        trace.write(json.dumps(entry) + "\n")


def _valid_outputs(outputs: Sequence[JudgeCaseOutput]) -> list[JudgeCaseOutput]:
    return [
        output
        for output in outputs
        if not output.judge_unavailable and output.final_score is not None
    ]


def _iteration_score(
    iteration: int,
    outputs: Sequence[JudgeCaseOutput],
    calibration: object,
    judge_report_path: Path,
) -> IterationScore:
    valid = _valid_outputs(outputs)
    scores = [output.final_score for output in valid if output.final_score is not None]
    score_mean = sum(scores) / len(scores) if scores else 0.0
    n_passed = sum(output.passed for output in valid)
    per_category = Counter(classify_failure(output).value for output in valid if not output.passed)

    report: dict[str, Any] = {}
    if judge_report_path.exists():
        report = json.loads(judge_report_path.read_text(encoding="utf-8"))
    summary = report.get("summary", {})
    ci_low, ci_high = wilson_interval(n_passed, len(valid))
    return IterationScore(
        iteration=iteration,
        score_mean=score_mean,
        score_ci_low=ci_low,
        score_ci_high=ci_high,
        n_cases=len(valid),
        n_passed=n_passed,
        pass_rate=n_passed / len(valid) if valid else 0.0,
        n_failing=len(valid) - n_passed,
        judge_agreement=getattr(calibration, "pearson_r", 0.0),
        judge_unavailable_count=summary.get("judge_unavailable_count", 0),
        per_category=dict(per_category),
    )


def _patch_signature(patch: PatchOperation) -> str:
    return json.dumps(
        {"op": patch.op, "path": patch.path, "value": patch.value},
        sort_keys=True,
        default=str,
    )


def _result_signature(
    cases: Sequence[JudgeCaseInput],
    outputs: Sequence[JudgeCaseOutput],
) -> str:
    cases_by_id = {case.case_id: case for case in cases}
    outputs_by_id = {output.case_id: output for output in outputs}
    rows = []
    for case_id in sorted(cases_by_id.keys() & outputs_by_id.keys()):
        case = cases_by_id[case_id]
        output = outputs_by_id[case_id]
        rows.append(
            {
                "case_id": case_id,
                "actual_answer": case.actual_answer,
                "citation_indices": case.citation_indices,
                "actual_tool_calls": case.actual_tool_calls,
                "det_score": output.det_score,
                "rub_score": output.rub_score,
                "final_score": output.final_score,
                "passed": output.passed,
                "checks": output.checks,
            }
        )
    return json.dumps(rows, sort_keys=True, default=str)


def _failure_counts(
    categorised: Sequence[tuple[str, FailureCategory]],
) -> dict[str, int]:
    return dict(Counter(category.value for _, category in categorised))


def _skipped_failure_reasons(
    categorised: Sequence[tuple[str, FailureCategory]],
    patches: Sequence[PatchOperation],
    selected_patch: PatchOperation | None,
) -> dict[str, str]:
    skipped: dict[str, str] = {}
    for case_id, category in categorised:
        if selected_patch is not None and case_id in selected_patch.targets_failure_ids:
            continue
        matching_patches = [patch for patch in patches if case_id in patch.targets_failure_ids]
        if matching_patches and selected_patch is not None:
            reason = "another targeted patch was selected for this optimizer iteration"
        elif matching_patches:
            reason = "all generated patches for this failure were already attempted"
        else:
            reason = f"no new patch was available for failure category {category.value}"
        skipped[case_id] = reason
    return skipped


async def run_optimizer(
    agent: AgentDefinition,
    cases: Sequence[JudgeCaseInput],
    citations_per_case: dict[str, list[JudgeCitation]],
    llm: LLMClient,
    *,
    output_dir: Path,
    use_llm_rubric: bool = True,
    max_iterations: int = MAX_ITERATIONS,
    target_score: float = TARGET_SCORE,
    improvement_threshold: float = 0.01,
    ci_seed: int = 42,
    judge_model: str | None = None,
    agent_evaluator: AgentEvaluator | None = None,
    judge_positions: int = 2,
    skip_deterministic_refusals: bool = True,
) -> tuple[AgentDefinition, list[ChangeLogEntry]]:
    """Run at most three targeted patch/evaluate/rollback rounds."""
    if not 1 <= max_iterations <= MAX_ITERATIONS:
        raise ValueError(f"max_iterations must be between 1 and {MAX_ITERATIONS}")
    if not 0.0 <= target_score <= 1.0:
        raise ValueError("target_score must be between 0 and 1")
    if improvement_threshold < 0.0:
        raise ValueError("improvement_threshold must be non-negative")

    output_dir.mkdir(parents=True, exist_ok=True)
    selected_judge_model = judge_model or get_settings().role_config("judge").model
    changelog: list[ChangeLogEntry] = []
    iteration_scores: list[IterationScore] = []
    current_agent = agent
    current_cases = list(cases)
    current_citations = citations_per_case
    attempted_patch_signatures: set[str] = set()
    (output_dir / "agent_v0.json").write_text(agent.model_dump_json(indent=2), encoding="utf-8")

    baseline_dir = output_dir / "iter_0"
    outputs, calibration = await run_judge(
        cases=current_cases,
        citations_per_case=current_citations,
        llm=llm,
        output_dir=baseline_dir,
        use_llm_rubric=use_llm_rubric,
        judge_model=selected_judge_model,
        trace_dir=output_dir,
        iteration=0,
        ci_seed=ci_seed,
        judge_positions=judge_positions,
        skip_deterministic_refusals=skip_deterministic_refusals,
    )
    iteration_scores.append(
        _iteration_score(0, outputs, calibration, baseline_dir / "judge_report.json")
    )
    current_score = iteration_scores[-1].pass_rate
    current_mean_score = iteration_scores[-1].score_mean
    final_report_path = baseline_dir / "judge_report.json"
    stop_reason = "no_failures"

    for iteration in range(1, max_iterations + 1):
        iteration_started = time.perf_counter()
        _append_trace(
            output_dir,
            "optimizer_iteration_started",
            {"iteration": iteration, "timestamp": time.time()},
        )
        valid_outputs = _valid_outputs(outputs)
        failing = [output for output in valid_outputs if not output.passed]
        categorised = [(output.case_id, classify_failure(output)) for output in failing]
        generated_patches = generate_patches(current_agent, categorised)

        if not categorised:
            stop_reason = "no_failures"
            _append_trace(
                output_dir,
                "optimizer_iteration_done",
                {
                    "iteration": iteration,
                    "duration_ms": (time.perf_counter() - iteration_started) * 1000,
                    "stop_reason": stop_reason,
                },
            )
            break
        patches = [
            patch
            for patch in generated_patches
            if _patch_signature(patch) not in attempted_patch_signatures
        ]
        if not patches:
            skipped = _skipped_failure_reasons(
                categorised,
                generated_patches,
                selected_patch=None,
            )
            reason = (
                "no targeted patch available"
                if not generated_patches
                else "all generated patches were already attempted"
            )
            changelog.append(
                ChangeLogEntry(
                    iteration=iteration,
                    patches=[],
                    score_before=current_score,
                    score_after=current_score,
                    per_category_failures=_failure_counts(categorised),
                    failure_ids_skipped=skipped,
                    kept=False,
                    rollback_reason=reason,
                    iteration_warning="iteration was not re-evaluated or patch had no effect",
                )
            )
            stop_reason = reason.replace(" ", "_")
            _append_trace(
                output_dir,
                "optimizer_iteration_done",
                {
                    "iteration": iteration,
                    "duration_ms": (time.perf_counter() - iteration_started) * 1000,
                    "stop_reason": stop_reason,
                    "failure_ids_skipped": skipped,
                },
            )
            break

        patch = patches[0]
        attempted_patch_signatures.add(_patch_signature(patch))
        skipped = _skipped_failure_reasons(categorised, generated_patches, patch)
        patches = [patch]
        candidate = apply_patches(current_agent, patches)
        current_definition = current_agent.model_dump(exclude={"iteration"})
        candidate_definition = candidate.model_dump(exclude={"iteration"})
        if candidate_definition == current_definition:
            entry = ChangeLogEntry(
                iteration=iteration,
                patches=patches,
                score_before=current_score,
                score_after=current_score,
                per_category_failures=_failure_counts(categorised),
                failure_ids_addressed=sorted(set(patch.targets_failure_ids)),
                failure_ids_skipped=skipped,
                kept=False,
                rollback_reason="no measured improvement",
                iteration_warning="iteration was not re-evaluated or patch had no effect",
            )
            changelog.append(entry)
            stop_reason = "no_measured_improvement"
            _append_trace(
                output_dir,
                "optimizer_iteration_done",
                {
                    "iteration": iteration,
                    "duration_ms": (time.perf_counter() - iteration_started) * 1000,
                    "stop_reason": stop_reason,
                    "failure_ids_addressed": entry.failure_ids_addressed,
                    "failure_ids_skipped": skipped,
                },
            )
            continue
        candidate_cases = current_cases
        candidate_citations = current_citations
        if agent_evaluator is not None:
            evaluated_cases, evaluated_citations = await agent_evaluator(candidate)
            candidate_cases = list(evaluated_cases)
            candidate_citations = evaluated_citations

        iteration_dir = output_dir / f"iter_{iteration}" / "after"
        candidate_outputs, candidate_calibration = await run_judge(
            cases=candidate_cases,
            citations_per_case=candidate_citations,
            llm=llm,
            output_dir=iteration_dir,
            use_llm_rubric=use_llm_rubric,
            judge_model=selected_judge_model,
            trace_dir=output_dir,
            iteration=iteration,
            ci_seed=ci_seed,
            judge_positions=judge_positions,
            skip_deterministic_refusals=skip_deterministic_refusals,
        )
        candidate_iteration = _iteration_score(
            iteration,
            candidate_outputs,
            candidate_calibration,
            iteration_dir / "judge_report.json",
        )
        iteration_scores.append(candidate_iteration)
        candidate_score = candidate_iteration.pass_rate

        improved = candidate_score > current_score
        score_gain = candidate_score - current_score
        below_threshold = improved and score_gain < improvement_threshold
        identical_results = _result_signature(current_cases, outputs) == _result_signature(
            candidate_cases, candidate_outputs
        )
        iteration_warning = (
            "iteration was not re-evaluated or patch had no effect" if identical_results else ""
        )
        if below_threshold:
            iteration_warning = (
                f"Score gain {score_gain:.4f} was below the "
                f"{improvement_threshold:.4f} threshold; stopping early."
            )
        addressed_ids = sorted(set(patch.targets_failure_ids))
        entry = ChangeLogEntry(
            iteration=iteration,
            score_before=current_score,
            score_after=candidate_score,
            patches=patches,
            per_category_failures=_failure_counts(categorised),
            failure_ids_addressed=addressed_ids,
            failure_ids_skipped=skipped,
            kept=improved,
            rollback_reason="" if improved else "no measured improvement",
            iteration_warning=iteration_warning,
        )
        changelog.append(entry)
        (output_dir / f"agent_v{candidate.iteration}.json").write_text(
            candidate.model_dump_json(indent=2),
            encoding="utf-8",
        )

        if not improved:
            log.warning(
                "Candidate did not improve pass rate (%.6f to %.6f); rolled back iteration %d.",
                current_score,
                candidate_score,
                iteration,
            )
            stop_reason = "no_measured_improvement"
            _append_trace(
                output_dir,
                "optimizer_iteration_done",
                {
                    "iteration": iteration,
                    "duration_ms": (time.perf_counter() - iteration_started) * 1000,
                    "score_before": current_score,
                    "score_after": candidate_score,
                    "kept": False,
                    "stop_reason": stop_reason,
                    "iteration_warning": iteration_warning,
                    "failure_ids_addressed": addressed_ids,
                    "failure_ids_skipped": skipped,
                },
            )
            continue

        current_agent = candidate
        current_cases = candidate_cases
        current_citations = candidate_citations
        outputs = candidate_outputs
        current_score = candidate_score
        current_mean_score = candidate_iteration.score_mean
        final_report_path = iteration_dir / "judge_report.json"
        if below_threshold:
            stop_reason = "score_gain_below_threshold"
            _append_trace(
                output_dir,
                "optimizer_iteration_done",
                {
                    "iteration": iteration,
                    "duration_ms": (time.perf_counter() - iteration_started) * 1000,
                    "score_before": entry.score_before,
                    "score_after": entry.score_after,
                    "score_gain": score_gain,
                    "improvement_threshold": improvement_threshold,
                    "kept": True,
                    "stop_reason": stop_reason,
                    "iteration_warning": iteration_warning,
                },
            )
            break
        if current_score >= target_score:
            stop_reason = "target_score_reached"
            _append_trace(
                output_dir,
                "optimizer_iteration_done",
                {
                    "iteration": iteration,
                    "duration_ms": (time.perf_counter() - iteration_started) * 1000,
                    "score_before": entry.score_before,
                    "score_after": entry.score_after,
                    "kept": True,
                    "stop_reason": stop_reason,
                },
            )
            break
        stop_reason = "maximum_iterations_reached"
        _append_trace(
            output_dir,
            "optimizer_iteration_done",
            {
                "iteration": iteration,
                "duration_ms": (time.perf_counter() - iteration_started) * 1000,
                "score_before": entry.score_before,
                "score_after": entry.score_after,
                "kept": True,
                "stop_reason": stop_reason,
            },
        )

    if final_report_path.exists():
        (output_dir / "judge_report.json").write_text(
            final_report_path.read_text(encoding="utf-8"),
            encoding="utf-8",
        )

    (output_dir / "optimizer_changelog.json").write_text(
        json.dumps([_entry_to_dict(entry) for entry in changelog], indent=2),
        encoding="utf-8",
    )
    (output_dir / "optimizer_status.json").write_text(
        json.dumps(
            {
                "rounds_configured": max_iterations,
                "rounds_run": len(changelog),
                "stop_reason": stop_reason,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    scorecard = Scorecard(
        run_id=output_dir.name,
        iterations=iteration_scores,
        final_score=current_score,
        final_mean_score=current_mean_score,
        ci_seed=ci_seed,
    )
    (output_dir / "scorecard.json").write_text(
        scorecard.model_dump_json(indent=2), encoding="utf-8"
    )
    (output_dir / "agent_final.json").write_text(
        current_agent.model_dump_json(indent=2),
        encoding="utf-8",
    )
    return current_agent, changelog


def _entry_to_dict(entry: ChangeLogEntry) -> dict[str, Any]:
    return entry.model_dump(mode="json")
