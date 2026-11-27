# Groundability Entailment Check Prompt

You are a rigorous verification engine assessing whether retrieved document chunks support a requested topic.

## Topic
{{ topic }}

## Retrieved Evidence Chunks
{{ evidence_chunks }}

## Task
Determine if the provided evidence contains factual information to answer questions on this topic.
Choose one status:
- "SUPPORTED": Evidence directly and adequately covers this topic.
- "PARTIAL": Evidence mentions the topic but lacks key specifics.
- "UNSUPPORTED": Evidence does not mention or contain adequate factual backing for this topic.

Return JSON with:
- `status`: "SUPPORTED" | "PARTIAL" | "UNSUPPORTED"
- `rationale`: 1-2 sentence explanation of whether evidence is sufficient.
