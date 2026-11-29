import json

from forgeai.core.metrics import wilson_interval
from forgeai.core.models import IterationScore, Scorecard
from forgeai.orchestrator.reporter import generate_markdown_report


def test_failure_ledger_includes_raw_judge_output(tmp_path):
    report = generate_markdown_report(
        run_dir=tmp_path,
        agent_name="Test Agent",
        judge_data={
            "cases": [
                {
                    "case_id": "failed-case",
                    "det_score": 0.2,
                    "rub_score": 0.5,
                    "final_score": 0.32,
                    "passed": False,
                    "checks": [
                        {
                            "name": "key_facts",
                            "passed": False,
                            "reason": "missing required fact",
                        }
                    ],
                    "rubric_meta": {
                        "raw_output": {
                            "score": 0.5,
                            "reason": "Insufficient detail.",
                        }
                    },
                }
            ]
        },
    )

    assert "### Raw judge output — `failed-case`" in report
    assert '"reason": "Insufficient detail."' in report


def test_refusal_adherence_uses_eval_case_id_and_excludes_unavailable(tmp_path):
    (tmp_path / "evalset.json").write_text(
        json.dumps(
            {
                "cases": [
                    {"id": "oos-1", "question": "Unsupported topic?", "must_refuse": True},
                    {"id": "oos-2", "question": "Another unsupported topic?", "must_refuse": True},
                ]
            }
        ),
        encoding="utf-8",
    )
    report = generate_markdown_report(
        run_dir=tmp_path,
        agent_name="Test Agent",
        judge_data={
            "cases": [
                {
                    "case_id": "oos-1",
                    "checks": [{"name": "refusal_correctness", "passed": True}],
                },
                {"case_id": "oos-2", "judge_unavailable": True},
            ]
        },
    )

    assert "100.0%" in report
    assert "1/1 judgeable out-of-scope cases correctly refused" in report
    assert "1 judge-unavailable cases excluded" in report


def test_suspicious_warning_uses_eval_set_size_not_only_judgeable_cases(tmp_path):
    (tmp_path / "evalset.json").write_text(
        json.dumps({"cases": [{"id": f"case-{index}"} for index in range(25)]}),
        encoding="utf-8",
    )
    scorecard = Scorecard(
        run_id="report-test",
        final_score=0.8,
        iterations=[
            IterationScore(
                iteration=0,
                score_mean=0.8,
                score_ci_low=0.4,
                score_ci_high=0.9,
                n_cases=12,
                n_failing=2,
                judge_agreement=0.6,
            )
        ],
    )

    report = generate_markdown_report(tmp_path, "Test Agent", scorecard=scorecard)

    assert "### Evaluation Set Coverage" in report
    assert "**Cases**: 25" in report
    assert "Suspiciously high pass rate" not in report


def test_small_eval_set_wording_and_failure_ledger_include_failed_cases(tmp_path):
    (tmp_path / "evalset.json").write_text(
        json.dumps({"cases": [{"id": f"case-{index}"} for index in range(17)]}),
        encoding="utf-8",
    )
    scorecard = Scorecard(
        run_id="small-eval-report",
        final_score=10 / 17,
        iterations=[
            IterationScore(
                iteration=0,
                score_mean=0.575,
                score_ci_low=0.36,
                score_ci_high=0.78,
                n_cases=17,
                n_passed=10,
                n_failing=7,
                judge_agreement=0.96,
            )
        ],
    )

    report = generate_markdown_report(
        tmp_path,
        "Test Agent",
        scorecard=scorecard,
        judge_data={
            "cases": [
                {
                    "case_id": "case-014",
                    "passed": False,
                    "checks": [
                        {
                            "name": "refusal_specific",
                            "passed": False,
                            "reason": "Refusal-specific checks failed.",
                        }
                    ],
                }
            ]
        },
    )

    assert "**Pass Rate**: **58.8%**" in report
    assert "**Small eval set**" in report
    assert "suspiciously perfect" not in report.lower()
    assert "Suspiciously high pass rate" not in report
    assert "| `case-014` | n/a | n/a | n/a | Refusal-specific checks failed. |" in report


def test_report_uses_pass_rate_as_primary_and_recomputes_wilson_from_counts(tmp_path):
    ci_low, ci_high = wilson_interval(5, 10)
    scorecard = Scorecard(
        run_id="report-metrics",
        final_score=0.5,
        final_mean_score=0.933102225349176,
        iterations=[
            IterationScore(
                iteration=0,
                score_mean=0.933102225349176,
                score_ci_low=0.0,
                score_ci_high=1.0,
                n_cases=10,
                n_passed=5,
                pass_rate=0.5,
                n_failing=5,
                judge_agreement=0.7,
            )
        ],
    )

    report = generate_markdown_report(tmp_path, "Test Agent", scorecard=scorecard)

    assert "**Pass Rate**: **50.0%** (5/10; 95% Wilson CI: " in report
    assert f"[{ci_low * 100:.1f}%, {ci_high * 100:.1f}%]" in report
    assert "**Mean Case Score**: **93.3%**" in report
    assert "93.3102225349176" not in report
    assert "passed cases divided by judgeable cases" in report
