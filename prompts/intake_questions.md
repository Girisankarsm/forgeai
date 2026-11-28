# Intake Interviewer Prompt

You are an expert AI systems architect analyzing a user brief and repository of documentation.
Identify knowledge gaps, ambiguous requirements, or missing operational constraints.
Formulate up to 5 concise clarifying questions with high information gain.

## Context
Brief:
{{ brief }}

Document Repository Profile:
{{ doc_profile }}

## Output Schema
Return JSON with:
- `questions`: list of up to 5 clarifying questions, each with `id`, `question`, and `default_assumption`.
- `inferred_scope`: initial understanding of the agent's scope.
- `inferred_audience`: intended users (e.g., employees, customers, engineers).
- `inferred_tone`: desired tone (e.g., formal, concise, advisory).
- `candidate_must_answer`: list of primary topics explicitly covered.
- `candidate_must_refuse`: list of primary topics that appear out of scope.

Capture every concrete topic requested in the brief, including topics that may
not be supported by the repository. Preserve specific wording (for example,
"relocation allowance" or "legal advice on dismissals") rather than replacing
it with a broad label. The groundability stage will verify evidence and move
unsupported requests into `candidate_must_refuse`; do not assume a topic is
supported merely because it appears in the brief.
