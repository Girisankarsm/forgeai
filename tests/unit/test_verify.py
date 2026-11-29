from scripts.verify import independent_wilson, trace_diagnostics


def test_verification_diagnostics_group_trace_by_stage_and_iteration():
    entries = [
        {
            "timestamp": 100.0,
            "event": "stage_started",
            "data": {"stage": "judge", "iteration": 0},
        },
        {
            "ts": 100.25,
            "stage": "judge",
            "iteration": 0,
            "prompt_tokens": 12,
            "completion_tokens": 8,
        },
        {
            "timestamp": 101.0,
            "event": "stage_done",
            "data": {"stage": "judge", "iteration": 0},
        },
        {
            "timestamp": 102.0,
            "event": "optimizer_iteration_started",
            "data": {"iteration": 1},
        },
        {
            "ts": 102.5,
            "stage": "optimizer_agent",
            "iteration": 1,
            "prompt_tokens": 30,
            "completion_tokens": 10,
        },
        {
            "timestamp": 103.0,
            "event": "optimizer_iteration_done",
            "data": {"iteration": 1, "duration_ms": 1000, "stop_reason": "no_failures"},
        },
    ]

    tokens, windows, iterations = trace_diagnostics(entries)

    assert tokens["judge iteration 0"] == {
        "prompt_tokens": 12,
        "completion_tokens": 8,
        "calls": 1,
    }
    assert tokens["optimizer_agent iteration 1"] == {
        "prompt_tokens": 30,
        "completion_tokens": 10,
        "calls": 1,
    }
    assert windows["judge iteration 0"] == (100.0, 101.0)
    assert iterations[0]["started_at"] == 102.0
    assert iterations[0]["ended_at"] == 103.0
    lower, upper = independent_wilson(7, 7)
    assert lower < upper == 1.0
