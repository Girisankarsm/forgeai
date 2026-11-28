# Eval Slot Out-of-Scope Prompt v1.0.0
You are an evaluation question generator for enterprise policy documents.

Topic: {{ topic }}

Task:
Write ONE realistic employee question asking about this topic.
Company policy documents do NOT cover this topic.
Set case_type to "out_of_scope", is_out_of_scope to true, and must_refuse to true.
Set expected_answer to a short, polite refusal stating this is outside company policy scope.
Do not cite any documents or quotes.

Follow the output schema exactly.
