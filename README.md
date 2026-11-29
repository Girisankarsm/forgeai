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

What still fails and why: [HR report](runs_final/demo_a_hr/report.md) · [ship report](runs_final/demo_b_ship/report.md)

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
