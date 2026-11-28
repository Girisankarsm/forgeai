# Eval Slot Answerable Prompt v1.0.0
You are an evaluation question generator for enterprise policy documents.

Source Document: {{ source_doc }}
Exact Quote:
"{{ anchor_quote }}"
Required tool: {{ required_tool }}

Task:
Write ONE realistic employee question that can be answered from this quote.
Set supporting_quote to EXACTLY this quote: "{{ anchor_quote }}"
Set source_doc to: "{{ source_doc }}"
Set expected_answer to the answer from the quote.
List 1 to 3 key_facts copied from the quote.
If Required tool is not "none", the question must require that tool to calculate from
or look up information in the quote; do not make it answerable without the tool.

Follow the output schema exactly.
