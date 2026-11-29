# Configuration

Copy `.env.example` to `.env` and set values for the local environment.
`forge` commands validate settings when they start; the API validates settings
when its application starts. Invalid values stop startup with an
`Invalid ForgeAI configuration` message.

## LLM roles

Each role has a model, temperature, and timeout setting:

| Role | Model | Temperature | Timeout |
|---|---|---|---|
| builder | `BUILDER_MODEL` (legacy alias: `DEFAULT_MODEL`) | `BUILDER_TEMPERATURE` | `BUILDER_TIMEOUT_SECONDS` |
| critic | `CRITIC_MODEL` (defaults to builder model) | `CRITIC_TEMPERATURE` | `CRITIC_TIMEOUT_SECONDS` |
| optimizer | `OPTIMIZER_MODEL` (defaults to builder model) | `OPTIMIZER_TEMPERATURE` | `OPTIMIZER_TIMEOUT_SECONDS` |
| judge | `JUDGE_MODEL` | `JUDGE_TEMPERATURE` | `JUDGE_TIMEOUT_SECONDS` |
| chat | `CHAT_MODEL` (defaults to builder model) | `CHAT_TEMPERATURE` | `CHAT_TIMEOUT_SECONDS` |
| embed | `EMBED_MODEL` | `EMBED_TEMPERATURE` | `EMBED_TIMEOUT_SECONDS` |

Unset role timeouts other than embedding inherit `REQUEST_TIMEOUT`. Embedding
temperature is retained in role configuration for a consistent schema; the
Ollama embeddings endpoint does not accept a temperature option.

## Runtime limits

- `STAGE_TIMEOUT_SECONDS` bounds one pipeline stage; default: 7,200 seconds.
- `RUN_TIMEOUT_SECONDS` bounds one execution attempt across all stages; default:
  14,400 seconds.
- `MAX_RETRIES` controls Ollama request retries.

A timeout marks the active stage failed, leaves existing run artifacts intact,
and writes the reason to `run_state.json`. Resuming a run starts a new execution
attempt with a fresh wall-clock budget; completed stages with matching input
hashes remain eligible for reuse.

## Services and storage

`LLM_PROVIDER=ollama` selects the default local Ollama server configured by
`OLLAMA_BASE_URL`. Set `LLM_PROVIDER=openai_compatible` to use
`OPENAI_COMPATIBLE_BASE_URL` and `OPENAI_COMPATIBLE_API_KEY` instead. The API
key is treated as a secret and is not included in run artifacts or traces.
`API_HOST`/`API_PORT` and `WEB_HOST`/`WEB_PORT` configure service binds.
`RUNS_DIR` is the filesystem source of truth for build artifacts.

Run `forge doctor` before a build to check Ollama connectivity and model
availability, write access to `RUNS_DIR`, and whether `API_PORT` is available.
