# ForgeAI System Architecture

```
                    +-----------------------------------------+
                    |            Foundry Frontend             |
                    | React 18 + Vite + Tailwind + Brutalist   |
                    +-----------------------------------------+
                                         │
                   REST / SSE Streams    │   POST /api/builds
                                         ▼
                    +-----------------------------------------+
                    |          FastAPI Application            |
                    | api/main.py (SSE broadcaster, endpoints)|
                    +-----------------------------------------+
                                         │
                                         ▼
                    +-----------------------------------------+
                    |         Orchestration Pipeline          |
                    +-----------------------------------------+
                      │           │            │           │
           1. Intake  │           │ 3. Generate│           │ 5. Critic-Loop
                      ▼           ▼            ▼           ▼
                 [IntakeStage] [Generator] [EvalGen] [Optimizer]
                      │           │            │           │
                      ▼           ▼            ▼           ▼
                 [GroundGuard] [Validator]  [4 Gates]  [Judge M6]
                      │           │                        │
                      +───────────┴────────────┬───────────+
                                               ▼
                              +---------------------------------+
                              |          Core Engines           |
                              | - Hybrid Retriever (BM25 + Dense|
                              | - AST Safe Calculator & Tools   |
                              | - Resilient Structured LLM      |
                              +---------------------------------+
```

## Key Layers & Separation of Concerns

1. **Ingest & Hybrid Retrieval (`src/forgeai/ingest/` & `src/forgeai/retrieval/`)**:
   - Extract raw text from PDF, DOCX, CSV, TXT, MD with robust encoding fallbacks.
   - Text chunking with deterministic character spans.
   - Hybrid ranking combining BM25Okapi and dense vectors via RRF ($k=60$) with tiny-corpus protections.

2. **Core Domain Models (`src/forgeai/core/models.py`)**:
   - Frozen immutable specifications (`Requirements`, `AgentDefinition`).
   - Rich outcome tracking (`CaseResult`, `Scorecard`, `PatchOperation`, `ChangeLogEntry`).

3. **Stage Pipeline (`src/forgeai/stages/`)**:
   - `intake.py`: Document profiling, interactive Q&A or automated discovery.
   - `groundability.py`: Strict check that requirements match corpus facts; flags ungrounded topics into `must_refuse_topics`.
   - `generator.py`: Generates the candidate `AgentDefinition` with verified prompt, tools, retrieval parameters.
   - `eval_generator.py`: Generates 4-gate validated evaluation dataset (answerable, out-of-scope, adversarial).

4. **Judge & Optimization Engine (`src/forgeai/judge/` & `src/forgeai/optimizer/`)**:
   - Deterministic checks (citation validity, phrase presence, refusal verification, tool correctness).
   - Position-bias swapped LLM rubric scoring.
   - Failure classification (retrieval miss, hallucination, wrong refusal, tool error).
   - Targeted patch generation and rollback guard on regression.

5. **Foundry Web Interface (`web/`)**:
   - Zero-radius brutalist design tokens.
   - 6 functional pages: 01 Brief, 02 Build, 03 Verdict, 04 Diffs, 05 Talk, 06 Archive.
