# ForgeAI Architecture

ForgeAI is a Python/FastAPI service and React/Vite web application. Build inputs,
status, and generated artifacts are stored in `runs/<run_id>/`; there is no
database.

## Build pipeline

The table in `src/forgeai/core/pipeline.py` is the canonical build-stage order,
dependency list, and primary artifact path. Run
`python scripts/generate_architecture.py` after changing that table. The unit
test `test_orchestrator_order_and_architecture_diagram_use_stage_table` checks
that the generated diagram in this document matches the code.

<!-- GENERATED PIPELINE GRAPH:START -->

```mermaid
flowchart TD
    intake["intake<br/>requirements.json"]
    groundability["groundability<br/>groundability.json"]
    generator["generator<br/>agent_final.json"]
    eval_generator["eval_generator<br/>evalset.json"]
    optimizer["optimizer<br/>scorecard.json"]
    intake --> groundability
    groundability --> generator
    generator --> eval_generator
    eval_generator --> optimizer
```
<!-- GENERATED PIPELINE GRAPH:END -->

The orchestrator dispatches these stages and persists run status in
`run_state.json`. Stages consume and produce files under the run directory.
The table lists one primary artifact per stage; stages may write additional
files.

## Runtime components

- `src/forgeai/api/` serves HTTP endpoints and the run event stream.
- `src/forgeai/cli/` provides the `forge build`, `forge chat`, `forge eval`,
  `forge report`, and `forge doctor` commands.
- `src/forgeai/stages/` implements intake, groundability, agent generation, and
  evaluation-set generation.
- `src/forgeai/optimizer/` classifies failures, creates targeted definition
  patches, and evaluates candidate iterations.
- `src/forgeai/judge/` combines deterministic checks with an optional
  position-swapped LLM rubric.
- `src/forgeai/ingest/` loads supported files and creates text chunks.
- `src/forgeai/retrieval/` combines BM25 and dense-vector ranks using reciprocal
  rank fusion; run indexes are persisted with run artifacts.
- `src/forgeai/llm/` defines the completion/embedding client interface, Ollama
  adapter, structured-output helper, and test-only fake client.
- `web/` contains the React/Vite interface.

Configuration is defined in `src/forgeai/settings.py` and documented in
`docs/CONFIGURATION.md`. Per-call and per-stage traces are appended to
`trace.jsonl` in each run directory.
