# Eval Quote Necessity Prompt v1.0.0
Question: {{ question }}
Single fact from {{ filename }}:
{{ quote }}

Task: Can this single fact alone fully and completely answer the question?
Instructions:
- If the question asks about multiple topics and this fact covers only one, answer false.
- Only answer true if this single fact alone contains 100% of all required facts to answer every part of the question.

Respond ONLY with valid JSON: {"can_fully_answer": true or false, "explanation": "one sentence"}
