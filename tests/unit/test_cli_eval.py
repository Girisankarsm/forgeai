import json

from forgeai.cli.main import _append_evaluation_record
from forgeai.core.metrics import wilson_interval


def test_eval_appends_labeled_wilson_result_without_changing_iterations(tmp_path):
    scorecard_path = tmp_path / "scorecard.json"
    original_iterations = [
        {
            "iteration": 0,
            "pass_rate": 10 / 17,
            "per_category": {"hallucination": 7},
        },
        {"iteration": 1, "pass_rate": 10 / 17},
    ]
    scorecard_path.write_text(
        json.dumps(
            {
                "run_id": "test-run",
                "iterations": original_iterations,
                "final_score": 10 / 17,
                "final_mean_score": 0.57,
            }
        ),
        encoding="utf-8",
    )
    judge_report_path = tmp_path / "judge_report.json"
    judge_report_path.write_text(
        json.dumps(
            {
                "summary": {
                    "n_cases": 17,
                    "passed": 16,
                    "mean_score": 0.978,
                    "judge_unavailable_count": 0,
                },
                "calibration": {"pearson_r": 0.149},
                "cases": [
                    {
                        "case_id": "case-format",
                        "passed": False,
                        "judge_unavailable": False,
                        "checks": [
                            {
                                "name": "refusal_correctness",
                                "passed": True,
                                "details": {
                                    "expected_refusal": True,
                                    "refused": True,
                                },
                            },
                            {
                                "name": "refusal_specific",
                                "passed": False,
                                "details": {"refused": True},
                            },
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    record = _append_evaluation_record(
        scorecard_path,
        judge_report_path,
        label="post_refusal_fix",
    )

    updated = json.loads(scorecard_path.read_text(encoding="utf-8"))
    expected_ci = wilson_interval(16, 17)
    assert updated["iterations"] == original_iterations
    assert updated["final_score"] == 16 / 17
    assert record["label"] == "post_refusal_fix"
    assert record["n_passed"] == 16
    assert record["n_cases"] == 17
    assert record["pass_rate"] == 16 / 17
    assert (record["pass_rate_ci_low"], record["pass_rate_ci_high"]) == expected_ci
    assert record["per_category"] == {"prompt_defect": 1}
    assert updated["evaluations"] == [record]
    assert record["timestamp"].endswith("Z")
