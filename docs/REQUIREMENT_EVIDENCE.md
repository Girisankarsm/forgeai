# Requirement evidence map

No separate nine-item assignment specification was present in the repository
when this map was written. These nine rows are an explicit interpretation of
the acceptance areas in the user-provided task, not a claim about an external
assignment rubric. Replace the row descriptions if the canonical rubric is
provided.

| # | Acceptance area | Primary proving files | Status / caveat |
|---|---|---|---|
| 1 | Build a document-grounded agent from a brief | `runs/demo_a_hr/requirements.json`, `runs/demo_a_hr/agent_final.json`, `runs/demo_a_hr/run_state.json` | Awaiting fresh demo artifacts |
| 2 | Retrieve document evidence and return citations | `runs/demo_a_hr/evalset.json`, `runs/demo_a_hr/iter_0/judge_report.json`, `tests/unit/test_chat_runner.py` | Evaluation evidence is not a substitute for a real chat transcript |
| 3 | Generate a balanced evaluation set with quality checks | `runs/demo_a_hr/evalset.json` (`quality_stats`), `runs/demo_a_hr/profile_selection.json`, `tests/unit/test_eval_generator_stage.py` | Ambiguous and two-document quotas have previously fallen short; report actual counts per run |
| 4 | Refuse unsupported and adversarial requests | `runs/demo_c_hostile/requirements.json`, `runs/demo_c_hostile/iter_0/judge_report.json`, `tests/unit/test_chat_runner.py`, `tests/unit/test_judge.py` | Awaiting fresh hostile-run and chat evidence |
| 5 | Select and execute tools only when requirements and documents justify them | `runs/demo_b_ship/requirements.json`, `runs/demo_b_ship/agent_v0.json`, `runs/demo_b_ship/trace.jsonl`, `tests/unit/test_generator_stage.py` | Awaiting fresh ship build and real tool-call transcript |
| 6 | Score cases and report pass-rate uncertainty | `runs/demo_a_hr/scorecard.json`, `runs/demo_a_hr/iter_0/judge_report.json`, `src/forgeai/judge/judge_stage.py` | Use each run's recorded Wilson interval; do not infer quality from easy cases alone |
| 7 | Apply targeted optimizer changes and roll back regressions | `runs/demo_a_hr/optimizer_changelog.json`, `runs/demo_a_hr/agent_v0.json`, `runs/demo_a_hr/agent_final.json`, `src/forgeai/optimizer/loop.py` | The implementation records rollback on a score regression; a harmful-patch experiment is not claimed here |
| 8 | Persist run state and expose the workflow through API/UI | `runs/demo_a_hr/run_state.json`, `tests/integration/test_api_persistence.py`, `tests/unit/test_run_state_api.py`, `screenshots/step0/` | Screenshots are illustrative; tests and run artifacts are stronger behavioral evidence |
| 9 | Provide repeatable CLI operation and package the demos | `pyproject.toml`, `src/forgeai/cli/main.py`, `Makefile`, `docs/ARCHITECTURE.md`, `prompts/README.md` | Fresh CLI runs and final package contents remain the operational proof |

The measured 3B dev benchmark is a documented limitation, not a pass claim:
`runs/run_speed_hr_3b_001/scorecard.json` records 7/24 passing cases
(0.6366666666666666 mean score). Its evaluation set contained 26 cases, of
which the dev profile selected 24. `runs/run_speed_hr_3b_001/evalset.json`
records an edge quota of
2/6, two-document quota of 1/3, and ambiguous quota of 0/2.
