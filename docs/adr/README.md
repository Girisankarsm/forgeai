# Architecture Decision Records (ADRs)

## Index
1. [ADR-001: Hexagonal / Ports-and-Adapters Architecture](file:///docs/adr/001-hexagonal-architecture.md)
2. [ADR-002: Dual-Layer Evaluation (Deterministic first, LLM rubric second)](file:///docs/adr/002-dual-layer-evaluation.md)
3. [ADR-003: Hybrid Retrieval with BM25 + Dense Cosine and RRF](file:///docs/adr/003-hybrid-retrieval-rrf.md)
4. [ADR-004: Strict Brutalist Design Language with High-Contrast Tokens](file:///docs/adr/004-brutalist-design-system.md)
5. [ADR-005: 5-Layer Resilient Structured LLM Calling](file:///docs/adr/005-resilient-structured-call.md)

---

### ADR-001: Hexagonal / Ports-and-Adapters Architecture
- **Context**: Autonomous agent building requires swappable components (LLM backends like Ollama/OpenAI, file parsers, retrieval stores, storage layers) without changing the orchestration core.
- **Decision**: Define strict protocols (`LLMClient`, `Stage[In, Out]`, `BaseTool`) and pass dependencies via constructor injection. Core models in `core/models.py` are strictly validated with Pydantic v2.
- **Status**: Accepted & Implemented.

### ADR-002: Dual-Layer Evaluation (Deterministic First, LLM Rubric Second)
- **Context**: Solely relying on LLM-as-a-judge suffers from position bias, self-preference, and cost.
- **Decision**: Deterministic checks execute first (citation validation, key fact containment, refusal policy adherence, tool call match) weighted at 60%. Position-bias swapped LLM rubric is weighted at 40%. Judge agreement is tracked via Pearson correlation.
- **Status**: Accepted & Implemented.

### ADR-003: Hybrid Retrieval with BM25 + Dense Cosine and RRF
- **Context**: Sparse retrieval excels at exact keyword and SKU matching (e.g. ship parts, policy clauses); dense vectors excel at semantic query matching.
- **Decision**: Use Reciprocal Rank Fusion ($k=60$) combining BM25Okapi and cosine embeddings. Built-in zero-IDF fallback safeguards small document collections.
- **Status**: Accepted & Implemented.

### ADR-004: Strict Brutalist Design Language with High-Contrast Tokens
- **Context**: ForgeAI is an industrial foundry tool for engineering agents, not a generic marketing SaaS.
- **Decision**: Enforce 0px border radius, 2px/4px solid `#111111` borders, hard cast shadows (`4px 4px 0 #111111`), Paper `#F7F6F2`, Surface `#EFEFEA`, Ink `#111111`, and International Klein Orange / Ember `#FF4F00`.
- **Status**: Accepted & Implemented.

### ADR-005: 5-Layer Resilient Structured LLM Calling
- **Context**: Local LLMs (e.g., Llama 3.2 via Ollama) frequently produce formatting irregularities, backtick markdown escapes, or slight JSON errors.
- **Decision**: Layer 1 (direct JSON parse) -> Layer 2 (markdown code-block extraction) -> Layer 3 (regex brace extraction) -> Layer 4 (Pydantic schema validation) -> Layer 5 (targeted error feedback retry).
- **Status**: Accepted & Implemented.
