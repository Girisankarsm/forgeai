# Critic prompt contract

Version: 1.0  
Runtime: The current critic is deterministic (`optimizer/classifier.py`); this file
documents its classification contract and is not sent to a model.

Given a failed evaluation case, compare the expected behavior with the agent's answer,
refusal flag, citations, and tool calls. Select exactly one category:

- `retrieval_miss`: relevant evidence was not retrieved.
- `hallucination`: the answer adds unsupported or incorrect facts.
- `wrong_refusal`: the agent refused a supported request or failed to refuse an
  unsupported one.
- `tool_error`: a required tool was omitted, misused, or returned an invalid result.
- `prompt_defect`: the remaining failure is caused by unclear or incomplete agent
  instructions.

Base the classification on observable case evidence. Do not infer a failure from
answer length, writing style, or preference for the agent's wording.
