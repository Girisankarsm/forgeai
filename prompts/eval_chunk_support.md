# Eval Chunk Support Check Prompt v1.0.0
Question: {{ question }}
Retrieved excerpt from {{ source_file }}:
{{ chunk_text }}

Task: Does this excerpt directly support or contain the answer to the question?
Respond ONLY with valid JSON: {"supports_answer": true or false, "reason": "one sentence"}
