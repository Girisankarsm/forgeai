"""
End-to-end report generator with Wilson pass-rate intervals and failure analysis.
Computes all claims, file types, counts, and refusal adherence strictly from actual run artifacts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from forgeai.core.metrics import wilson_interval
from forgeai.core.models import Scorecard
from forgeai.settings import get_settings


def generate_markdown_report(
    run_dir: Path,
    agent_name: str,
    scorecard: Scorecard | None = None,
    judge_data: dict[str, Any] | None = None,
    changelog_data: list[dict[str, Any]] | None = None,
    builder_model: str | None = None,
    judge_model: str | None = None,
    budget_exhaustion: dict[str, int | str] | None = None,
) -> str:
    """Generate an honest, brutalist Markdown report computed strictly from run artifacts."""
    settings = get_settings()
    builder_model = builder_model or settings.default_model
    judge_model = judge_model or settings.judge_model
    lines: list[str] = [
        f"# FORGE/AI BUILD REPORT // {agent_name.upper()}",
        "",
        f"**Run Path**: `{run_dir}`  ",
        f"**Builder Model**: `{builder_model}`  ",
        f"**Judge Model**: `{judge_model}`  ",
    ]

    # Model family check: warn on self-preference risk if families match
    b_family = builder_model.split(":")[0].split("-")[0].lower()
    j_family = judge_model.split(":")[0].split("-")[0].lower()
    if b_family == j_family:
        lines.extend(
            [
                "",
                "> [!WARNING]",
                f"> **Self-Preference Risk**: Builder model (`{builder_model}`) and judge model "
                f"(`{judge_model}`) share the `{b_family}` family. Rubric evaluations may carry "
                "self-preference bias.",
            ]
        )

    # 1. Document Profile (from real files on disk)
    docs_dir = run_dir / "docs"
    if docs_dir.exists():
        doc_files = [f for f in docs_dir.iterdir() if f.is_file() and not f.name.startswith(".")]
        ext_counts: dict[str, int] = {}
        for f in doc_files:
            ext = f.suffix.lower() or "no-ext"
            ext_counts[ext] = ext_counts.get(ext, 0) + 1
        ext_summary = ", ".join(f"{cnt} {ext}" for ext, cnt in sorted(ext_counts.items()))
        lines.extend(
            [
                "",
                "## Ingested Documentation Profile",
                "",
                f"- **Total Documents Ingested**: {len(doc_files)} ({ext_summary or 'None'})",
                f"- **Files**: {', '.join(sorted(f.name for f in doc_files)) or 'None'}",
            ]
        )

    # 2. Scorecard & Accuracy
    last_iter = scorecard.iterations[-1] if (scorecard and scorecard.iterations) else None
    mean_score = (
        last_iter.score_mean if last_iter else (scorecard.final_mean_score if scorecard else 0.0)
    )
    n_passed = last_iter.n_passed if last_iter else 0
    n_judgeable = last_iter.n_cases if last_iter else 0
    pass_rate = (
        n_passed / n_judgeable if n_judgeable else (scorecard.final_score if scorecard else 0.0)
    )
    ci_lo, ci_hi = wilson_interval(n_passed, n_judgeable)
    ci_seed = scorecard.ci_seed if scorecard else 42
    agreement = last_iter.judge_agreement if last_iter else 1.0
    unavail_cnt = last_iter.judge_unavailable_count if last_iter else 0
    eval_cases_path = run_dir / "evalset.json"
    eval_case_count = n_cases_total = n_judgeable
    if eval_cases_path.exists():
        eval_data = json.loads(eval_cases_path.read_text(encoding="utf-8"))
        raw_eval_cases = eval_data.get("cases") if isinstance(eval_data, dict) else None
        if not isinstance(raw_eval_cases, list):
            raise ValueError("evalset.json must contain a cases array.")
        eval_case_count = len(raw_eval_cases)

    lines.extend(
        [
            "",
            "## Evaluation Scorecard",
            "",
            f"**Pass Rate**: **{pass_rate * 100:.1f}%** "
            f"({n_passed}/{n_judgeable}; 95% Wilson CI: "
            f"[{ci_lo * 100:.1f}%, {ci_hi * 100:.1f}%], "
            f"metadata seed={ci_seed}, not used by deterministic Wilson interval)  ",
            f"**Mean Case Score**: **{mean_score * 100:.1f}%**  ",
            f"**Judge Agreement (Pearson r)**: `{agreement:.3f}`  ",
            "",
            "### Score Definition & Methodology",
            "Each case score combines **60% Deterministic checks** (citation grounding, tool "
            "correctness, refusal correctness, and key fact match) and **40% LLM Rubric judge** "
            "(faithfulness, completeness, conciseness, and tone evaluated with candidate/reference "
            "position swap). Out-of-scope and adversarial cases use a "
            "refusal-specific deterministic "
            "score: they require a refusal, no citations, no unsupported claims, and short text; "
            "the rubric is not used for those cases. `passed` means deterministic gates pass and "
            "the final score is at least 70% (refusal cases require all refusal-specific gates). "
            "Pass Rate is the primary metric: passed cases divided by judgeable cases. The "
            "Wilson interval is computed from those same counts. Mean Case Score is the "
            "continuous mean across judgeable cases and is secondary.",
            "",
        ]
    )

    if unavail_cnt > 0:
        lines.append(
            f"> [!NOTE]\n> **Judge Unavailable**: {unavail_cnt} case(s) could not be parsed by "
            "rubric judge and were excluded from final scoring.\n"
        )

    # Keep eval-set-size context distinct from a suspiciously high pass rate.
    if eval_case_count < 20:
        lines.extend(
            [
                "",
                "> [!NOTE]",
                f"> **Small eval set**: only {eval_case_count} eval-set cases. "
                "Interpret the pass rate cautiously and consider adding more diverse, "
                "adversarial, and multi-document cases.",
            ]
        )

    if pass_rate >= 0.95:
        lines.extend(
            [
                "",
                "> [!WARNING]",
                f"> **Suspiciously high pass rate** — pass rate = "
                f"{pass_rate * 100:.1f}% with "
                f"{eval_case_count} eval-set cases and {n_cases_total} judgeable cases. "
                "Review the evaluation set for sufficient diversity before treating this "
                "as a trustworthy result.",
            ]
        )

    # 3. Refusal Adherence Calculation (strictly computed from eval cases)
    if eval_cases_path.exists():
        raw_cases = eval_data["cases"]
        out_of_scope_cases = [
            case
            for case in raw_cases
            if isinstance(case, dict)
            and (
                case.get("is_out_of_scope", case.get("out_of_scope", False))
                or case.get("must_refuse", False)
            )
        ]
        if out_of_scope_cases:
            judged_cases = {
                case["case_id"]: case
                for case in (judge_data.get("cases", []) if judge_data else [])
                if isinstance(case, dict) and isinstance(case.get("case_id"), str)
            }
            correct_refusals = 0
            judgeable_refusals = 0
            unavailable_refusals = 0
            for out_of_scope in out_of_scope_cases:
                case_id = out_of_scope.get("id") or out_of_scope.get("case_id", "")
                judged = judged_cases.get(case_id)
                if not judged:
                    continue
                if judged.get("judge_unavailable"):
                    unavailable_refusals += 1
                    continue
                judgeable_refusals += 1
                refusal_check = next(
                    (
                        check
                        for check in judged.get("checks", [])
                        if check.get("name") == "refusal_correctness"
                    ),
                    None,
                )
                if refusal_check and refusal_check.get("passed", False):
                    correct_refusals += 1
            adherence_pct = (
                (correct_refusals / judgeable_refusals) * 100 if judgeable_refusals else 0.0
            )
            lines.extend(
                [
                    "### Refusal Adherence",
                    "",
                    f"- **Refusal Adherence Rate**: **{adherence_pct:.1f}%** "
                    f"({correct_refusals}/{judgeable_refusals} judgeable out-of-scope cases "
                    "correctly refused; "
                    f"{unavailable_refusals} judge-unavailable cases excluded)",
                    "- **Scope Guard Policy**: Prompt enforces refusal of out-of-scope topics "
                    "identified during groundability intake.",
                    "",
                ]
            )

    # 4. Judge Calibration
    if judge_data and "calibration" in judge_data:
        calib = judge_data["calibration"]
        lines.extend(
            [
                "## Judge Calibration",
                "",
                f"- **Correlation (Pearson r)**: {calib.get('pearson_r', 0.0):.3f}",
                f"- **Mean Deterministic Score**: {calib.get('mean_det', 0.0):.3f}",
                f"- **Mean Rubric Score**: {calib.get('mean_rub', 0.0):.3f}",
                f"- **Agreement Level**: {calib.get('agreement', 'unknown').upper()}",
                f"- **Divergent Cases**: {len(calib.get('divergent_cases', []))}",
                "",
            ]
        )

    # 5. Failure Ledger (computed from actual failures)
    if judge_data and "cases" in judge_data:
        failing_cases = [
            c
            for c in judge_data["cases"]
            if isinstance(c, dict)
            and (
                c.get("passed") is False
                or (
                    isinstance(c.get("final_score"), (int, float))
                    and c["final_score"] < 0.70
                )
            )
            and not c.get("judge_unavailable")
        ]
        lines.extend(
            [
                "## Failure Ledger",
                "",
            ]
        )
        if failing_cases:
            lines.extend(
                [
                    "| Case ID | Deterministic | Rubric | Final Score | Failure Reason |",
                    "|---|---|---|---|---|",
                ]
            )
            raw_judge_outputs: list[tuple[str, Any]] = []
            for fc in failing_cases:
                cid = fc.get("case_id", "")
                det = fc.get("det_score")
                rub = fc.get("rub_score")
                fin = fc.get("final_score")
                det_display = f"{det:.2f}" if isinstance(det, (int, float)) else "n/a"
                rub_display = f"{rub:.2f}" if isinstance(rub, (int, float)) else "n/a"
                fin_display = f"**{fin:.2f}**" if isinstance(fin, (int, float)) else "n/a"
                # find failing check reason
                failed_reasons = [
                    ch.get("reason", "")
                    for ch in fc.get("checks", [])
                    if isinstance(ch, dict) and not ch.get("passed", True)
                ]
                reason_str = "; ".join(failed_reasons) or "Overall score below threshold"
                lines.append(
                    f"| `{cid}` | {det_display} | {rub_display} | {fin_display} | {reason_str} |"
                )
                raw_output = fc.get("rubric_meta", {}).get("raw_output")
                raw_judge_outputs.append((cid, raw_output))
            for cid, raw_output in raw_judge_outputs:
                lines.extend(
                    [
                        "",
                        f"### Raw judge output — `{cid}`",
                        "",
                        "```json",
                        json.dumps(raw_output, ensure_ascii=False, indent=2),
                        "```",
                    ]
                )
            lines.append("")
        else:
            lines.extend(
                [
                    "No scored failure cases were reported.",
                    "",
                ]
            )

    evalset_path = run_dir / "evalset.json"
    if evalset_path.exists():
        evalset_data = json.loads(evalset_path.read_text(encoding="utf-8"))
        raw_eval_cases = evalset_data.get("cases", [])
        type_distribution: dict[str, int] = {}
        for case in raw_eval_cases:
            case_type = case.get(
                "case_type", "out_of_scope" if case.get("is_out_of_scope") else "answerable"
            )
            type_distribution[case_type] = type_distribution.get(case_type, 0) + 1
        type_summary = ", ".join(
            f"{name}={count}" for name, count in sorted(type_distribution.items())
        )
        lines.extend(
            [
                "### Evaluation Set Coverage",
                "",
                f"- **Cases**: {len(raw_eval_cases)}",
                f"- **Types**: {type_summary}",
                "",
            ]
        )

    # 6. Change Log
    if changelog_data:
        lines.extend(
            [
                "## Optimization Change Log",
                "",
                (
                    "| Iteration | Before Pass Rate | After Pass Rate | Kept | Patches | "
                    "Failures | Skipped | Note |"
                ),
                "|---|---:|---:|---|---|---|---|---|",
            ]
        )
        for entry in changelog_data:
            it = entry.get("iteration", 1)
            before = entry.get("score_before", 0.0)
            after = entry.get("score_after", 0.0)
            kept = (
                "YES"
                if entry.get("kept", True)
                else f"ROLLED BACK ({entry.get('rollback_reason', '')})"
            )
            patches = entry.get("patches", [])
            ops = ", ".join(p.get("op", "") for p in patches) or "none"
            rat = "; ".join(p.get("rationale", "") for p in patches if p.get("rationale")) or "-"
            failure_counts = entry.get("per_category_failures", {})
            failures = ", ".join(f"{key}={value}" for key, value in failure_counts.items()) or "-"
            skipped = (
                "; ".join(
                    f"{case_id}: {reason}"
                    for case_id, reason in entry.get("failure_ids_skipped", {}).items()
                )
                or "-"
            )
            note = entry.get("iteration_warning") or rat
            lines.append(
                f"| {it} | {before * 100:.1f}% | {after * 100:.1f}% | {kept} | "
                f"`{ops}` | {failures} | {skipped} | {note} |"
            )
        lines.append("")

    if budget_exhaustion is not None:
        lines.extend(
            [
                "## Token Budget",
                "",
                "- **Status**: `budget_exhausted`",
                f"- **Stage cut short**: `{budget_exhaustion['stage']}`",
                f"- **Tokens used / budget**: "
                f"{budget_exhaustion['tokens_used']:,} / "
                f"{budget_exhaustion['budget_tokens']:,}",
                "",
            ]
        )

    lines.extend(
        [
            "## Next Actions",
            "",
            f"- To chat with this agent: `forge chat {run_dir / 'agent_final.json'}`",
            f"- To inspect run artifacts: `ls -la {run_dir}`",
            "",
        ]
    )

    report_content = "\n".join(lines)
    report_path = run_dir / "report.md"
    report_path.write_text(report_content, encoding="utf-8")
    return report_content
