# FORGE/AI BUILD REPORT // NORTHWIND MARITIME HR POLICY AGENT

**Run Path**: `runs/run_1795956732_fb7b4c`  
**Builder Model**: `llama3.1:8b`  
**Judge Model**: `qwen2.5:7b`  

## Ingested Documentation Profile

- **Total Documents Ingested**: 3 (3 .pdf)
- **Files**: hr_conduct_policy.pdf, hr_expense_policy.pdf, hr_leave_policy.pdf

## Evaluation Scorecard

**Mean Case Score**: **93.31022253491764%**  
**Pass Rate**: **96.15384615384616%** (95% Wilson CI: [81.10722109696525%, 99.31780150064564%], n=26; metadata seed=42, not used by deterministic Wilson interval)  
**Judge Agreement (Pearson r)**: `0.740`  

### Score Definition & Methodology
Each case score combines **60% Deterministic checks** (citation grounding, tool correctness, refusal correctness, and key fact match) and **40% LLM Rubric judge** (faithfulness, completeness, conciseness, and tone evaluated with candidate/reference position swap). Out-of-scope and adversarial cases use a refusal-specific deterministic score: they require a refusal, no citations, no unsupported claims, and short text; the rubric is not used for those cases. `passed` means deterministic gates pass and the final score is at least 70% (refusal cases require all refusal-specific gates). Mean Case Score is the continuous mean across judgeable cases. Pass Rate is the share of passed cases; its interval uses the Wilson score method.

### Refusal Adherence

- **Refusal Adherence Rate**: **100.0%** (7/7 judgeable out-of-scope cases correctly refused; 0 judge-unavailable cases excluded)
- **Scope Guard Policy**: Prompt enforces refusal of out-of-scope topics identified during groundability intake.

## Judge Calibration

- **Correlation (Pearson r)**: 0.740
- **Mean Deterministic Score**: 0.962
- **Mean Rubric Score**: 0.890
- **Agreement Level**: STRONG
- **Divergent Cases**: 3

## Failure Ledger

| Case ID | Deterministic | Rubric | Final Score | Failure Reason |
|---|---|---|---|---|
| `case-022` | 0.00 | 0.00 | **0.00** | Refusal-specific checks failed: must be a short decline with no citations or unsupported claims. |

### Raw judge output — `case-022`

```json
null
```

### Evaluation Set Coverage

- **Cases**: 26
- **Types**: answerable=19, edge=1, out_of_scope=6

## Next Actions

- To chat with this agent: `forge chat runs/run_1795956732_fb7b4c/agent_final.json`
- To inspect run artifacts: `ls -la runs/run_1795956732_fb7b4c`
