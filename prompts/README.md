# Prompt inventory

Runtime prompt templates are kept in this directory. The inventory below
distinguishes files referenced by the application from the document-synthesis
template, for which no runtime reference was found in the source scan.

| Purpose | Prompt files |
|---|---|
| Intake | `intake_system.md`, `intake_questions.md` |
| Groundability | `groundability_system.md`, `groundability_check.md` |
| Agent generation | `agent_generator_system.md`, `agent_generator.md` |
| Evaluation generation | `eval_generator_system.md`, `eval_generator.md`, `eval_slot_answerable.md`, `eval_slot_out_of_scope.md`, `eval_slot_ambiguous.md`, `eval_slot_two_doc.md`, `eval_chunk_support.md`, `eval_quote_necessity.md` |
| Judge | `judge_system.md`, `judge_rubric.md` |
| Optimizer patch rules (runtime-loaded) | `optimizer_rule_hallucination.md`, `optimizer_rule_prompt_defect.md`, `optimizer_rule_tool_error.md`, `optimizer_rule_wrong_refusal.md` |
| Chat | `chat_system.md`, `chat_refusal_detection_system.md`, `chat_refusal_detection.md` |
| Structured-output repair | `structured_json_repair.md` |
| Other templates | `critic.md`, `optimizer.md`, `document_synthesis.md` — present in the prompt directory; no runtime loader reference was found |

Build artifacts in `runs/<run_id>/` are the source of truth for the prompt
hashes used during that run; this inventory does not imply that every listed
template is executed by every workflow.
