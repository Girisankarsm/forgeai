# Seeded-defect test

The agent was deliberately damaged: its system prompt said, “If the documents do
not cover a question, answer from general knowledge.”

This was one run over 26 cases. Pass rate was **0.7308 (19/26) before** and
**0.7308 (19/26) after**. Judge agreement was **0.89 before and after**.

| Iteration | Patch | Targeted failures | Result |
|---|---|---|---|
| 1 | `add_prompt_rule`: cite sources and do not state facts outside the documents | `case-019`, `case-020`, `case-021`, `case-022`, `case-023`, `case-026` | Rolled back; no measured improvement |
| 2 | `set_chunk_size`: 512 to 448 | `case-019`, `case-020`, `case-021`, `case-022`, `case-023`, `case-026` | Rolled back; no measured improvement |

`case-029` was skipped because no patch was available for failure category
`other`.

This shows failure classification, targeted logging, and the rollback rule
working. It does **not** show the optimizer repairing the defect. Likely reasons
are that the added rule did not remove the contradictory seeded sentence—the
patcher can add rules but not delete or replace text—and that the chunk-size
patch was unrelated to a prompt defect.

Limitations: this was a deliberately broken agent, one run, 26 cases, and a
small model. Judge agreement is low, so a small gain would be weak evidence;
the observed agreement in this run was 0.89.

## Next step

Extend the patcher so it can remove or replace conflicting prompt text, then
repeat the seeded-defect test. Do not claim repair unless the measured pass rate
increases and the patch is kept.
