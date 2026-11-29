# ForgeAI project brief

## What it is

ForgeAI is a local-first agent builder. A user supplies a short brief and reference files; the backend derives requirements, drafts a document-grounded agent definition, creates evaluation cases, runs the candidate against those cases, and makes a small number of targeted prompt/configuration changes. A generated agent can then be used through a chat endpoint and the Talk UI. It is not a general-purpose autonomous agent framework: the implemented product is a fixed build-and-evaluate workflow plus a constrained document QA runner.

## Architecture diagram

![ForgeAI architecture](architecture.svg)

## Stack found in the repository

- **Backend:** Python 3.11+, FastAPI, Uvicorn, Pydantic v2 and pydantic-settings. `httpx` calls the model server; `tenacity` retries selected network errors; `structlog` and Python logging are used for logs. `anyio` supports async work and `sse-starlette` streams events.
- **Model runtime:** Ollama's chat and embeddings HTTP endpoints by default, with an optional OpenAI-compatible chat/embedding adapter. Defaults in `Settings` are `llama3.1:8b` (builder/chat), `qwen2.5:7b` (judge), and `nomic-embed-text` (embeddings). These are defaults, not evidence that a model is installed or running.
- **Ingestion/retrieval:** `pypdf`, `python-docx`, standard-library CSV/text handling, NumPy, and `rank-bm25`. Text/Markdown/PDF/DOCX/CSV are supported. Chunks and embeddings are stored as local JSON/NumPy files; there is no vector DB dependency.
- **Frontend:** React 18, TypeScript, Vite, React Router, TanStack Query, Zod and Tailwind CSS. It has Brief, Build, Verdict, Diffs, Talk and Archive pages.
- **Packaging/operations:** Hatchling package, `forge` CLI, Docker multi-stage build and Docker Compose with Ollama. Run outputs are persisted beneath `runs/<run_id>/`.
- **Developer tooling present:** pytest/pytest-asyncio, Ruff, mypy, Hypothesis; on the frontend, Vitest, Playwright, ESLint and axe. Tests exist, but I did not run them for this scan.

## End-to-end flow

1. `POST /api/runs` saves the brief and uploaded documents in a run directory, writes initial state/config, creates an `OllamaClient`, and starts the orchestrator in a background task. The UI receives progress through SSE.
2. **Intake** profiles the uploaded corpus and turns the brief into typed requirements. The API supports a requirements review checkpoint.
3. **Groundability** chunks documents, builds the hybrid retrieval index, checks required topics against retrieved evidence, and records supported/unsupported topics. Unsupported topics feed into the refusal requirements.
4. **Generator** asks the LLM for a typed `AgentDefinition` containing the system prompt, refusal policy and retrieval settings. Tool choices are derived from must-answer topics and the document manifest, then validated against the tool registry.
5. **Eval generator** creates a suite of cases, including answerable and out-of-scope scenarios, then applies validation/quality gates.
6. **Optimizer** runs the candidate agent on the cases, combines deterministic checks and an LLM rubric score, classifies failures, applies targeted patches and reevaluates. The loop is capped at three rounds and rolls back a score regression. Reports, scorecards and a change log are written to the run folder.
7. **Chat** loads the final agent definition and corpus index, applies refusal checks, retrieves evidence, builds a prompt, calls the LLM and returns an answer contract with citations/confidence/refusal status.

## Algorithms and data structures actually used

- **Chunking:** sliding character windows (default 512 characters, 64 overlap) with whitespace/newline boundary adjustment; each chunk carries a deterministic ID, source filename and character offsets.
- **Sparse retrieval:** BM25Okapi over lowercased word tokens. A small term-frequency bonus is added for tiny corpora to mitigate BM25's behavior on one/two-document sets.
- **Dense retrieval:** embed document chunks at index-build time; embed each query at search time; rank by cosine similarity. If query embedding fails, dense retrieval is skipped and sparse ranking remains available.
- **Fusion:** Reciprocal Rank Fusion with `k=60` and configurable `hybrid_alpha` (default appears in agent config); ranks are combined, normalized and top-k selected. This is rank fusion, not a single learned relevance model.
- **Citation selection:** answer/chunk token overlap heuristic, with an additional numeric-fact overlap check when the answer contains quantities. This is a practical heuristic, not a proof that every cited sentence is entailed.
- **Evaluation statistics:** deterministic score plus rubric score weighted 0.60/0.40; Wilson interval for pass rate and a calibration calculation are produced. The optimizer compares average scores and rejects candidates that regress.
- **State/resume:** sequential stage state machine, per-stage input hashes, JSON state snapshots and append-only JSONL trace. Changed inputs invalidate cached downstream stages; interrupted running stages reset to pending on recovery.

## Design patterns

- **Ports/adapters:** `LLMClient` is the interface; `OllamaClient` and `FakeLLMClient` are adapters. Stages depend on the client abstraction.
- **Pipeline/state machine:** `Orchestrator` dispatches a fixed ordered series of stages and emits progress events.
- **Typed contracts:** Pydantic models validate stage inputs/outputs, agent definitions, API data and structured model responses.
- **Registry:** `ToolRegistry` collects built-in tool implementations and exports their schemas.
- **Strategy-like separation:** deterministic checks and LLM rubric judging are separate scoring paths that can be combined or toggled.
- **Patch/apply/evaluate loop:** failure categories map to targeted patch operations; candidate changes are evaluated and can be rolled back on regression.

## How the LLM parts work

`LLMClient.complete()` and `.embed()` are the shared interface. `OllamaClient` posts chat messages to `/api/chat`; the optional OpenAI-compatible adapter uses the chat-completions and embeddings wire formats. The adapters accept structured response formats where supported and retry selected timeout/network failures. For structured stages, `structured_call()` parses the response with Pydantic, retries with validation feedback, attempts a JSON repair prompt, and returns a `StageFailure` sentinel if recovery fails. Calls record metadata such as provider, model, token counts, latency and prompt hash in `trace.jsonl`; provider credentials are not included.

The build stages use prompt files under `prompts/` and structured outputs. The chat runner uses a normal completion with a system prompt containing the generated agent instructions and retrieved source excerpts; it keeps a short conversation history. The judge uses another prompt/model path to assess cases. This is model orchestration using prompts, retrieval and typed output validation; there is no model training or fine-tuning code in the repository.

## What is present vs. what is not

- Present: local Ollama integration, document parsing, BM25+dense retrieval, prompt-based agent generation, evaluation, deterministic checks, rubric judge, targeted optimizer, trace/report artifacts, API, web interface and demos.
- Present: an OpenAI-compatible provider adapter, in addition to the default local Ollama adapter. This does not imply that a hosted endpoint is configured or available.
- Not found in the scanned implementation: a database, a dedicated vector database, OCR for scanned PDFs, model training/fine-tuning, distributed job queue, or production deployment infrastructure beyond the supplied Docker setup.
- The tool package defines calculator, CSV lookup, weather and current-date tools. `ChatRunner` wires calculator and CSV lookup into the chat path; do not assume every registered tool is operational end-to-end just because it is registered.
- The chat runner contains literal refusal heuristics for prompt-injection-like text, unsupported topics, and the words “bitcoin”/“cryptocurrency”. Those are implementation details and broad keyword rules, not a comprehensive security boundary.
- `Settings` declares environment-backed fields without a `FORGEAI_` prefix. The provided Compose file sets `FORGEAI_*` variables (including provider/model values). From the inspected settings definition these names do not map automatically to fields; validate/fix deployment configuration before relying on those Compose overrides.

## Source entry points

- `src/forgeai/api/main.py` — REST/SSE API, run lifecycle, chat routes.
- `src/forgeai/orchestrator/orchestrator.py` — stage order, persistence and resume.
- `src/forgeai/stages/` — intake, groundability, agent generation and eval generation.
- `src/forgeai/ingest/` and `src/forgeai/retrieval/hybrid.py` — parsing, chunking and retrieval.
- `src/forgeai/runner/chat_runner.py` — generated-agent runtime.
- `src/forgeai/judge/` and `src/forgeai/optimizer/` — scoring, failure classification and iteration.
- `src/forgeai/llm/` — model interface, Ollama adapter, structured output recovery and test fake.
- `web/src/` — frontend application.
