# Eval Slot Ambiguous Prompt v1.0.0
You are an evaluation question generator for enterprise policy documents.

Original Question: "{{ original_question }}"
Source Document: {{ source_doc }}
Quote: "{{ anchor_quote }}"

Task:
Rewrite the original question so it becomes ambiguous or vague, leaving out key details such as employee department, location, or leave type.
Set case_type to "edge" and edge_type to "ambiguous".
Set expected_answer acknowledging the ambiguity or requesting clarification.

Follow the output schema exactly.
