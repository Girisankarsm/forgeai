# ForgeAI

**ForgeAI is an autonomous factory that builds, tests, critiques, and improves document-grounded AI agents from a short natural-language brief.**

Give ForgeAI a brief and a folder of documents. It asks a small set of clarifying questions, checks whether the requested topics are supported by the documents, generates a complete agent definition, creates an evaluation set, judges the agent, applies targeted fixes, and writes an honest run report.

This project is not a chatbot. It is the orchestration system that produces and validates a chatbot.

![ForgeAI architecture](docs/architecture.svg)

## What ForgeAI Builds

From a brief such as:

> “Answer HR policy questions for shore staff, but refuse relocation and legal advice.”

ForgeAI can produce:

- A structured requirements document
- A grounded system prompt
- Chunking and retrieval settings
- A deterministic tool-selection plan
- A JSON output contract
- A generated evaluation set with expected answers and source grounding
- Per-case judge results
- Before-and-after optimization logs
- A final agent and honest report

The generated agent can then run through the CLI or web chat interface.

## End-to-End Pipeline

```text
Brief + documents
        |
        v
1. Intake and requirements
        |
        v
2. Groundability guard
        |
        v
3. Agent definition and tool selection
        |
        v
4. Generated evaluation suite
        |
        v
5. Deterministic checks + LLM judge
        |
        v
6. Failure classification
        |
        v
7. Targeted optimizer patches
        |
        v
8. Re-run, score, and report
```

### 1. Intake

- Reads the brief and document inventory
- Asks no more than five clarifying questions
- Supports interactive CLI/web intake and unattended `--auto` mode
- Writes a structured requirements document containing scope, audience, tone, supported topics, refused topics, assumptions, and risks
- Records the run transcript and final requirements

### 2. Groundability Guard

Before generating an agent, ForgeAI checks requested topics against retrieved document evidence.

- Supported topics are included in the agent scope
- Partial topics become risks or constrained requirements
- Unsupported topics become explicit refusal rules
- The guard prevents the generated prompt from inventing unsupported answers

### 3. Agent Generator

The agent generator produces a declarative JSON definition containing:

- System prompt
- Chunk size and overlap
- Hybrid retrieval settings
- `top_k` and minimum retrieval score
- Tool attachments
- Output contract
- Refusal policy
- Generation rationale
- Groundability summary

Tool selection is validated against the requirements and document manifest. The registry is also available to the generic chat runner.

### 4. Evaluation Generator

The evaluator creates cases from document facts rather than a fixed handwritten test list.

It attempts to cover:

- Answerable questions
- Out-of-scope questions
- Ambiguous questions
- Two-document edge cases
- Adversarial prompt-injection cases
- Tool-needed cases

Each answerable case carries:

- A generated question
- An expected answer
- Key facts
- Source document
- Supporting quote
- Quote offsets

### 5. Judge

The judge combines:

- Deterministic citation checks
- Key-fact matching
- Refusal detection
- Tool-call validation
- An LLM rubric for faithfulness, completeness, conciseness, and tone

Scoring mitigates common judge failure modes through a separate judge model, no answer-position swap in the current scorecard, deterministic checks, a concise rubric, human-review flags, and reported judge-agreement metrics.

### 6. Critic and Optimizer

Failures are classified as:

- Retrieval miss
- Prompt defect
- Hallucination
- Wrong refusal
- Tool error
- Other

The optimizer applies targeted patches instead of regenerating the complete agent. It is limited to three rounds and records:

- Before and after scores
- Patch operations
- Failure IDs addressed
- Rollback reasons
- Stop reason
- Optimizer trace events

### 7. Honest Reporting

Every run persists a Markdown report and machine-readable artifacts, including remaining failures, limitations, judge confidence, score intervals, and optimization history.

## Tool Registry

| Tool | Purpose |
|---|---|
| `csv_lookup` | Search and read rows from attached CSV documents |
| `calculator` | Perform deterministic arithmetic |
| `weather` | Fetch keyless public weather data through Open-Meteo |
| `current_date` | Resolve the current date and relative date phrases |

The agent generator does not attach tools indiscriminately. For example, an HR agent should attach no weather or procurement tools.

## Demo Runs

Two different end-to-end runs are committed for review.

### Demo A: Northwind Maritime HR Assistant

**Documents:** 3 HR policy PDFs

**Scope:** annual leave, sick leave, parental leave, travel and expenses, and code of conduct

**Supported evidence:** leave entitlements, travel limits, expense claim rules, and conduct rules

**Explicit refusals:** relocation, visa information, and legal advice

**Result:** 25 of 26 cases passed, with a 96.2% pass rate and a 93.31% mean score.

The demo also demonstrates correct tool exclusion: no weather, CSV, calculator, or unrelated tools were attached.

Artifacts:

- [Brief](runs_final/demo_a_hr/brief.txt)
- [Requirements](runs_final/demo_a_hr/requirements.json)
- [Agent definition](runs_final/demo_a_hr/agent_final.json)
- [Evaluation set](runs_final/demo_a_hr/evalset.json)
- [Scorecard](runs_final/demo_a_hr/scorecard.json)
- [Report](runs_final/demo_a_hr/report.md)
- [Trace](runs_final/demo_a_hr/trace.jsonl)
- [Optimizer status](runs_final/demo_a_hr/optimizer_status.json)

### Demo B: Vessel Spares Procurement

**Documents:** one CSV catalogue and one supplier terms document

**Scope:** spare-part lookup, pricing, minimum quantities, freight, payment terms, warranty, and returns

**Tools selected:** `csv_lookup` and `calculator`

**Tools excluded:** weather and unrelated HTTP tools

**Committed result:** 17 of 20 scored cases passed, with an 85% pass rate.

Artifacts:

- [Brief](runs_final/demo_b_ship/brief.txt)
- [Requirements](runs_final/demo_b_ship/requirements.json)
- [Agent definition](runs_final/demo_b_ship/agent_final.json)
- [Evaluation set](runs_final/demo_b_ship/evalset.json)
- [Scorecard](runs_final/demo_b_ship/scorecard.json)
- [Report](runs_final/demo_b_ship/report.md)
- [Trace](runs_final/demo_b_ship/trace.jsonl)
- [Optimizer log](runs_final/demo_b_ship/optimizer_changelog.json)

Both demo directories contain supporting requirements, chunks, embeddings, judge reports, groundability reports, run configuration, run state, and iteration artifacts.

## Seeded-Defect Evidence

A deliberately damaged HR agent is retained as a rollback and failure-classification demonstration.

- [Seeded-defect JSON](runs_final/seeded_defect_hr/seeded_defect_summary.json)
- [Failing and patched artifacts](runs_final/seeded_defect_hr)

The seeded run shows that harmful or no-op patches can be detected and rolled back. It does not claim measured repair improvement.

## Installation

### Requirements

- Python 3.11+
- Ollama
- Node.js for the web UI
- One or more local Ollama models

### Backend

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### Pull Local Models

```bash
ollama pull llama3.1:8b
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
```

Start Ollama in a separate terminal:

```bash
ollama serve
```

Check the installation:

```bash
forge doctor
```

### Web UI

```bash
./start.sh
```

The UI provides Brief, Build, Judge/Verdict, Diffs, Chat, and Archive views.

## Usage

### Build an Agent

```bash
forge build \
  "Answer HR policy questions for shore staff and refuse unsupported legal or relocation advice." \
  --docs /path/to/documents \
  --auto \
  --profile final
```

Common options:

```text
--docs <folder>             Document folder
--auto                      Skip interactive clarifying questions
--profile dev|final         Evaluation and judge profile
--builder-model <model>     Builder model
--judge-model <model>       Judge model
--no-cache                  Start a fresh run
--run-id <id>               Resume an existing run
```

### Resume or Chat

```bash
forge chat runs/<run_id>/agent_final.json
```

If the chat runner has no answerable grounding, it refuses or asks for clarification instead of inventing unsupported facts.

### Start the API

```bash
python scripts/run_api.py
```

The API exposes run creation, state, SSE events, scorecards, artifacts, checkpoints, chat, and archive operations.

## Run Artifacts

A ForgeAI run is persisted under `runs/<run_id>/`.

```text
brief.txt
requirements.json
requirements.md
groundability.json
agent_v0.json
agent_final.json
evalset.json
eval_stats.json
chunks.json
embeddings.npy
iter_<n>/
judge_report.json
scorecard.json
optimizer_changelog.json
optimizer_status.json
report.md
trace.jsonl
run_state.json
run_config.json
budget_usage.json
```

Committed evidence for the two main demos is kept in `runs_final/`.

## Architecture

```text
React / TypeScript UI
        |
        v
FastAPI + Server-Sent Events
        |
        v
Orchestrator
  - intake
  - groundability
  - agent generation
  - eval generation
  - judge
  - optimizer
        |
        +--> Ollama local models
        +--> Hybrid retrieval
        +--> Tool registry
        +--> File-based run artifacts
        +--> Generic chat runner
```

More detail:

- [Architecture diagram](docs/architecture.svg)
- [Architecture documentation](docs/ARCHITECTURE.md)
- [Requirement evidence map](docs/REQUIREMENT_EVIDENCE.md)
- [Intake demonstration](docs/INTAKE_DEMO.md)
- [Seeded-defect evidence](docs/SEEDED_DEFECT.md)

## Testing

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

Most unit tests use fake model responses. The committed demo runs provide real local-model evidence.

## Project Status and Known Limitations

ForgeAI is a strong, working orchestration prototype, but the repository explicitly documents gaps that should not be hidden:

- Demo A missed the original two-document and ambiguous eval-generation quotas.
- Demo B is a secondary, earlier-version result with weak judge agreement.
- Demo evidence predates some final code changes.
- No demo yet proves a measured optimizer repair improvement.
- Citation lists can include more retrieved chunks than an answer actually uses.
- Intake auto mode records assumptions rather than an interactive transcript.
- The demo scorecards use small case counts, so confidence intervals remain wide.
- Single frontend test failures or environment-specific UI test issues must be checked before submission.
- A manual keyboard and screen-reader accessibility pass has not been completed.
- Upload identity currently relies on file names rather than cryptographic file identity.

These limitations are treated as evidence, not hidden as successful behavior.

## Repository Layout

```text
src/forgeai/       Backend package
prompts/           Committed stage prompts
tests/             Backend tests
web/               React + TypeScript UI
scripts/           Verification and demo utilities
runs_final/        Main committed demo evidence
runs_old/          Historical and failed runs kept for learning
docs/              Architecture and requirement evidence
```

## Project Assessment

Implemented:

- Intake and requirements
- Groundability guard
- Declarative agent generation
- Tool registry and validation
- Generated evaluations
- Deterministic and LLM judging
- Failure classification
- Targeted optimizer patches and rollback
- Honest reports and persisted traces
- CLI, API, and web runtime
- Two different committed demos

Not fully demonstrated:

- Complete eval quotas in fresh final-code demos
- Measured optimizer improvement
- Final end-to-end rebuild of both demos
- Human checkpoint and other optional stretch goals

## License

Add a license file if you plan to publish or share this repository publicly.
