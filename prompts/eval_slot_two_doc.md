# Eval Slot Two-Document Prompt v1.0.0
You are an evaluation question generator for enterprise policy documents.

Document A ({{ source_doc_a }}):
"{{ anchor_quote_a }}"

Document B ({{ source_doc_b }}):
"{{ anchor_quote_b }}"
Shared evidence terms: {{ shared_terms }}

Task:
Write ONE realistic employee question that requires information from BOTH quotes to be fully answered.
Neither document quote alone can answer the entire question.
Set source_docs to ["{{ source_doc_a }}", "{{ source_doc_b }}"].
Set supporting_quotes with both quotes.
Provide the combined expected_answer and key_facts from both quotes.
Include a shared evidence term in the question so the connection is explicit.

Follow the output schema exactly.
