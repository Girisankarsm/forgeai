# ForgeAI: the agent that builds agents

ForgeAI takes a one-paragraph brief and a folder of documents (PDF, CSV, DOCX, TXT, MD). It produces a tested agent: requirements, an agent definition, a generated eval set, a judged scorecard and an honest report. It runs on local open models through Ollama.

## Quick start

```
python3.11 -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"
ollama pull llama3.1:8b && ollama pull qwen2.5:7b
ollama serve                      # keep running in another terminal
forge doctor                      # checks Ollama, models, run storage, API port
forge build --help                # build an agent from a brief and a document folder
forge chat runs/<run_id>/agent_final.json
./start.sh                        # web UI (Brief, Build, Verdict, Diffs, Talk to it, Archive)
```

Builder model: `llama3.1:8b`. Judge model: `qwen2.5:7b` (a different family, to limit self-preference).

## Pipeline

Intake (requirements, at most 5 questions, or `--auto` with recorded assumptions) -> Groundability guard -> Agent generator (with a deterministic tool validator) -> Eval generator (quality gates) -> Judge (deterministic checks first, LLM second) -> Critic-optimizer (typed patches, rollback, at most 3 iterations) -> Report. Every stage persists its output, and a run can be resumed.

## Requirement 1: Intake interviewer

The CLI and web UI ask at most 5 clarifying questions.
The two committed demo builds used `--auto` for unattended operation.
See [docs/INTAKE_DEMO.md](docs/INTAKE_DEMO.md) for the interactive intake demo and final requirements.

## Demo A: HR policy assistant (3 PDFs)

Run: `runs_final/demo_a_hr` (run id `run_1795956732_fb7b4c`).
Brief: answer Northwind Maritime shore-staff questions on leave, travel and expenses, and conduct; refuse anything the policies do not cover.

| Item | Result |
|---|---|
| Eval cases | 26 (19 answerable, 6 out-of-scope, 1 edge) |
| Passed | 25 of 26, pass rate 96.2% |
| 95% Wilson interval | about 81.1% to 99.3% (small sample, so the interval is wide) |
| Judge agreement | see `scorecard.json` |
| Tools attached | none (correct for HR) |
| Groundability | relocation and legal advice flagged unsupported and turned into must-refuse rules |
| Optimizer | no patch made; see below |

The single failure (`case-022`, a weather question) was a correct refusal marked wrong by an over-strict refusal check. The judge's own reason says the refusal was correct. The agent was not at fault.

Manual checks in the chat UI and CLI (not part of the scored set): annual leave gives 24 days with a citation; the hotel cap gives USD 250 per night; a USD 80 supplier gift must be declared to the Compliance Officer within 7 days; leave taken during a business trip is deducted from the annual balance (answer cites the expense policy, which points to the leave policy); a relocation allowance question is refused.

## Demo B: ship-spares procurement (CSV + 2 PDFs)

Run: `runs_final/demo_b_ship`. Built with an earlier code version and ended `completed_with_warnings`. Treat it as a secondary result.

| Item | Result |
|---|---|
| Tools attached | `csv_lookup` and `calculator`, no weather tool |
| Eval cases | 24 generated, 20 scored (dev profile) |
| Passed | 17 of 20, pass rate 85% |
| 95% Wilson interval | 64.0% to 94.8% |
| Judge agreement | 0.24 (low) |

## Seeded-defect test

The deliberately damaged HR agent remained at 0.7308 (19/26) pass rate before and after optimization; both patches were rolled back. This demonstrates failure classification and rollback, not repair. See [docs/SEEDED_DEFECT.md](docs/SEEDED_DEFECT.md) for measurements and limitations.

## Groundability proof

An accidental run mixed HR and supplier files. The guard found no leave or expense evidence and marked those topics unsupported. The agent then refused them. It is kept as `runs_old/mixed_corpus_guard_check`.

## Judge defences

- Deterministic checks first: citation points to a real retrieved chunk, key facts matched by normalized and fuzzy matching, refusal detected, tool-call correctness.
- LLM judge second, with a rubric, only for what the checks cannot decide.
- Different model family from the builder (self-preference).
- Each answer is scored on its own, so there is no position-swap step.
- The rubric has no length signal (verbosity bias).
- Low-confidence cases are flagged for human review.
- Judge agreement is reported, and its low value is stated below as a limitation.

## Known limitations (stated plainly)

1. **Eval set quotas missed (requirement 4).** In Demo A the generator produced two-document 0 of 3, ambiguous 0 of 2 and edge 1 of 6. The system detected this itself and reported it as a warning. Fixing it needs a generator prompt change and a full rebuild of about 30 minutes on a local 8B model, which did not fit the time available. The cross-document and ambiguity behaviour was checked by hand in chat only. Those checks are not generated cases and are not scored.
2. **Optimizer has no measured improvement.** Demo A had one failure, a judge error, so no patch was made. Demo B kept a patch that changed no score, and the rule to roll back no-op patches was added afterwards. No run yet shows a failing agent improved by a patch.
3. **Judge reliability.** Agreement was 0.24 on Demo B. Scores carry large uncertainty. An over-strict refusal check failed a correct answer in Demo A. The check was relaxed afterwards and has a regression test.
4. **Evidence predates the last code changes.** Demo A and Demo B were built before the final judge, optimizer, refusal-template and metric changes. Those changes are covered by the fake-LLM test suite (242 backend and 57 frontend tests) but have not been re-run end to end on a real model.
5. **Citation lists are broad.** Answers list all retrieved chunks, including some that do not support the answer.
6. **Intake ran in auto mode.** No interview transcript is recorded; assumptions are recorded instead.
7. **Small models.** Eval generation takes 9 to 17 minutes, and the Ollama server dropped connections in earlier runs. A retry (3 attempts) and a `forge doctor` pre-check were added.
8. **Latency meter** shows the sum of model-call time, which can exceed elapsed wall-clock time.
9. **Upload check** compares file names only.
10. **Accessibility:** the UI passes automated axe checks. A manual keyboard and screen-reader pass has not been done.

## Next steps, in order

1. Fix the eval generator prompt so it meets the two-document, ambiguous and edge quotas, then rebuild Demo A and Demo B on the final code.
2. Improve the judge rubric and re-score; report agreement on both demos.
3. Run a seeded-defect agent through the optimizer to show a measured improvement.
4. Trim citation lists to the chunks the answer used.

## Tests

`pytest` (242 passed, 1 skipped real-Ollama smoke test), `ruff`, `mypy`, frontend lint, type-check and Vitest (57 tests). Most tests use a fake LLM. Real-model evidence is the committed demo runs.

## Layout

`src/forgeai/` (core, llm, ingest, retrieval, tools, stages, judge, optimizer, orchestrator, runner, api, cli), `web/` (React UI), `prompts/` (all prompts, including eval generation), `runs_final/` (committed demo artifacts), `runs_old/` (earlier and failed attempts kept as evidence), `docs/`.
