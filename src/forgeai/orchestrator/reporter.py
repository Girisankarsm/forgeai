"""
End-to-end report generator with bootstrap confidence intervals and failure analysis.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from forgeai.core.models import Scorecard


def generate_markdown_report(
    run_dir: Path,
    agent_name: str,
    scorecard: Scorecard | None = None,
    judge_data: dict[str, Any] | None = None,
    changelog_data: list[dict[str, Any]] | None = None,
) -> str:
    """Generate a clean, professional, brutalist Markdown report of the run."""
    lines: list[str] = [
        f"# FORGE/AI BUILD REPORT // {agent_name.upper()}",
        "",
        f"**Run Path**: `{run_dir}`  ",
    ]

    if scorecard:
        last_iter = scorecard.iterations[-1] if scorecard.iterations else None
        mean_score = last_iter.score_mean if last_iter else scorecard.final_score
        ci_lo = last_iter.score_ci_low if last_iter else 0.0
        ci_hi = last_iter.score_ci_high if last_iter else 0.0
        agreement = last_iter.judge_agreement if last_iter else 1.0

        lines.extend([
            f"**Final Accuracy**: **{mean_score * 100:.1f}%** (95% CI: [{ci_lo * 100:.1f}%, {ci_hi * 100:.1f}%])  ",
            f"**Judge Agreement (Pearson r)**: `{agreement:.3f}`  ",
            "",
            "## Scorecard Summary",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Iterations | {len(scorecard.iterations)} |",
            f"| Total Cases | {last_iter.n_cases if last_iter else 'N/A'} |",
            f"| Failing Cases | {last_iter.n_failing if last_iter else 'N/A'} |",
            f"| Final Score | {scorecard.final_score * 100:.1f}% |",
            "",
        ])

    if judge_data and "calibration" in judge_data:
        calib = judge_data["calibration"]
        lines.extend([
            "## Judge Calibration",
            "",
            f"- **Correlation (Pearson r)**: {calib.get('pearson_r', 0.0):.3f}",
            f"- **Mean Deterministic Score**: {calib.get('mean_det', 0.0):.3f}",
            f"- **Mean Rubric Score**: {calib.get('mean_rub', 0.0):.3f}",
            f"- **Agreement Level**: {calib.get('agreement', 'unknown').upper()}",
            f"- **Divergent Cases**: {len(calib.get('divergent_cases', []))}",
            "",
        ])

    if changelog_data:
        lines.extend([
            "## Optimization Change Log",
            "",
            "| Iteration | Before | After | Kept | Patches | Rationale |",
            "|---|---|---|---|---|---|",
        ])
        for entry in changelog_data:
            it = entry.get("iteration", 1)
            before = entry.get("score_before", 0.0)
            after = entry.get("score_after", 0.0)
            kept = "YES" if entry.get("kept", True) else f"ROLLED BACK ({entry.get('rollback_reason', '')})"
            patches = entry.get("patches", [])
            ops = ", ".join(p.get("op", "") for p in patches) or "none"
            rat = "; ".join(p.get("rationale", "") for p in patches if p.get("rationale")) or "-"
            lines.append(f"| {it} | {before * 100:.1f}% | {after * 100:.1f}% | {kept} | `{ops}` | {rat} |")
        lines.append("")

    lines.extend([
        "## Next Actions",
        "",
        "- To chat with this agent: `forge chat " + str(run_dir / "agent_v0.json") + "`",
        "- To review failures interactively: open the web foundry at `http://localhost:5173`",
        "",
    ])

    report_content = "\n".join(lines)
    report_path = run_dir / "report.md"
    report_path.write_text(report_content, encoding="utf-8")
    return report_content
