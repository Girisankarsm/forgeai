# ForgeAI

ForgeAI takes a one-paragraph brief and a folder of documents, then produces a
document-grounded agent with requirements, retrieval and tool settings, an output
contract, generated evaluation cases, judge results, targeted optimization logs,
and a final report. It runs locally through Ollama.

## Demo Video

[Watch the ForgeAI project demo](https://drive.google.com/file/d/1lTPAn_CDMiG63VoylT7YeHDvEAm8ZD1O/view?usp=sharing)

## Demo Results

| Demo | Brief and documents | Result | Evidence |
|---|---|---|---|
| HR | Northwind Maritime shore-staff policy: 3 PDFs | 25/26 passed (96.2%); mean score 93.31%; judge agreement 0.740 | [requirements](runs_final/demo_a_hr/requirements.json) · [agent](runs_final/demo_a_hr/agent_final.json) · [eval set](runs_final/demo_a_hr/evalset.json) · [scorecard](runs_final/demo_a_hr/scorecard.json) · [report](runs_final/demo_a_hr/report.md) |
| Ship spares | Vessel procurement catalogue CSV + supplier terms | 17/20 scored cases passed (85.0%); mean score 92.35%; judge agreement 0.236 | [requirements](runs_final/demo_b_ship/requirements.json) · [agent](runs_final/demo_b_ship/agent_final.json) · [eval set](runs_final/demo_b_ship/evalset.json) · [scorecard](runs_final/demo_b_ship/scorecard.json) · [report](runs_final/demo_b_ship/report.md) |

Demo A did not attach tools. Demo B attached `csv_lookup` and `calculator`,
with no weather tool.

## Core Requirements

| # | Requirement | Status | Evidence |
|---|---|---|---|
| 1 | Intake interviewer; structured requirements; at most 5 questions | **Met** | [intake stage](src/forgeai/stages/intake.py) · [demo requirements](runs_final/demo_a_hr/requirements.json) |
| 2 | Groundability guard | **Met** | [guard](src/forgeai/stages/groundability.py) · [HR result](runs_final/demo_a_hr/groundability.json) |
| 3 | Agent generator: prompt, retrieval, tools, output contract | **Met** | [generator](src/forgeai/stages/generator.py) · [HR definition](runs_final/demo_a_hr/agent_final.json) · [ship definition](runs_final/demo_b_ship/agent_final.json) |
| 4 | Generated eval set with answerable, refused and edge cases | **Partial** | [generator](src/forgeai/stages/eval_generator.py) · [eval stats](runs_final/demo_a_hr/eval_stats.json) · [warning](runs_final/demo_a_hr/eval_generation_warning.json); both demos missed the eval quotas |
| 5 | Judge: grounded, correct, refusal, tool checks | **Partial** | [judge](src/forgeai/judge/judge_stage.py) · [HR report](runs_final/demo_a_hr/judge_report.json) · [ship report](runs_final/demo_b_ship/judge_report.json) |
| 6 | Critic–optimizer loop with classification, targeted patches and logs | **Partial** | [optimizer](src/forgeai/optimizer/loop.py) · [changelog](runs_final/demo_b_ship/optimizer_changelog.json); no measured repair improvement is shown |
| 7 | Honest final report and remaining-failure reporting | **Met** | [HR report](runs_final/demo_a_hr/report.md) · [ship report](runs_final/demo_b_ship/report.md) |
| 8 | Runnable generic chat runner | **Met** | [chat runner](src/forgeai/runner/chat_runner.py) · [CLI](src/forgeai/cli/main.py) |
| 9 | Two complete demos | **Partial** | [HR artifacts](runs_final/demo_a_hr) · [ship artifacts](runs_final/demo_b_ship); both miss required eval quotas |

## Quick Start

Requires Python 3.11+, Ollama, and Node.js for the web UI.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

ollama pull llama3.1:8b
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
ollama serve

forge doctor
```

Build an agent:

```bash
forge build "Answer shore-staff HR policy questions and refuse unsupported advice." \
  --docs /path/to/documents \
  --auto
```

Chat with it:

```bash
forge chat runs/<run_id>/agent_final.json
```

Start the web UI:

```bash
./start.sh
```

Useful options include `--profile dev|final`, `--builder-model`,
`--judge-model`, `--no-cache`, and `--run-id`.

## How It Works

```text
brief + documents
  -> intake requirements
  -> groundability check
  -> agent definition
  -> generated evaluation set
  -> deterministic checks + LLM judge
  -> failure classification
  -> targeted patch / rollback
  -> re-run and report
```

The orchestrator persists one run directory, stages, traces, artifacts and
scorecards. FastAPI and SSE expose build progress to the React UI. Ollama
provides the local builder and judge models; hybrid retrieval combines document
chunks, dense embeddings and lexical retrieval.

Architecture:
[diagram](docs/architecture.svg) · [documentation](docs/ARCHITECTURE.md)

## Known Limitations

- Eval quotas were missed in both committed demos: ambiguous, two-document and
  edge-case coverage is incomplete.
- No demo shows a measured optimizer repair improvement.
- Demo B judge agreement is low (0.236), so its 85% pass rate is uncertain.
- Demo A and Demo B predate the latest judge, optimizer, refusal-template and
  metric changes.
- In the last full Vitest run, 72 frontend tests passed and one failed.
- Token-budget enforcement is implemented, but it is not demonstrated in the
  demos, and a single model call can exceed the remaining budget.
- The app is not hosted; it is designed to run locally.
- Demo B is a secondary/earlier-version run.
- One seeded-defect run demonstrates patch rollback and failure classification,
  not repair.
- Demo citation lists can include retrieved chunks that were not used by the
  answer.
- Intake demos used `--auto`, so they record assumptions rather than a full
  interactive transcript.
- The README no longer claims answer-position swapping or hosting as completed
  features.

## Repository Layout

```text
src/forgeai/       pipeline, models, retrieval, tools, judge, optimizer, API and CLI
prompts/           committed stage prompts
runs_final/        two main demos and seeded-defect evidence
runs_old/          earlier and failed attempts retained as evidence
tests/             backend tests
web/src/           React and TypeScript UI
web/tests/         frontend tests
scripts/           verification and demo utilities
docs/              architecture and evidence documentation
```

## Tests

Backend:

```bash
pytest
ruff check .
mypy src
```

Frontend:

```bash
cd web
npm ci
npm run lint
npm run type-check
npm test -- --run
```
