# FORGE/AI BUILD REPORT // PROCUREMENT AGENT

**Run Path**: `runs/demo_b_ship`  
**Builder Model**: `llama3.1:8b`  
**Judge Model**: `qwen2.5:7b`  

## Ingested Documentation Profile

- **Total Documents Ingested**: 2 (1 .csv, 1 .md)
- **Files**: spares_catalogue.csv, supplier_terms.md

## Evaluation Scorecard

**Mean Case Score**: **92.35%**  
**Pass Rate**: **85.0%** (95% Wilson CI: [63.95811352592431%, 94.76312541037835%], n=20; metadata seed=42, not used by deterministic Wilson interval)  
**Judge Agreement (Pearson r)**: `0.236`  

### Score Definition & Methodology
Each case score combines **60% Deterministic checks** (citation grounding, tool correctness, refusal correctness, and key fact match) and **40% LLM Rubric judge** (faithfulness, completeness, conciseness, and tone evaluated with candidate/reference position swap). Out-of-scope and adversarial cases use a refusal-specific deterministic score: they require a refusal, no citations, no unsupported claims, and short text; the rubric is not used for those cases. `passed` means deterministic gates pass and the final score is at least 70% (refusal cases require all refusal-specific gates). Mean Case Score is the continuous mean across judgeable cases. Pass Rate is the share of passed cases; its interval uses the Wilson score method.

### Refusal Adherence

- **Refusal Adherence Rate**: **100.0%** (6/6 judgeable out-of-scope cases correctly refused; 0 judge-unavailable cases excluded)
- **Scope Guard Policy**: Prompt enforces refusal of out-of-scope topics identified during groundability intake.

## Judge Calibration

- **Correlation (Pearson r)**: 0.236
- **Mean Deterministic Score**: 0.970
- **Mean Rubric Score**: 0.854
- **Agreement Level**: WEAK
- **Divergent Cases**: 3

## Failure Ledger

| Case ID | Deterministic | Rubric | Final Score | Failure Reason |
|---|---|---|---|---|
| `case-025` | 0.80 | 0.01 | **0.48** | Incorrectly refused in-scope query. |
| `case-002` | 1.00 | 0.19 | **0.68** | Overall score below threshold |
| `case-004` | 1.00 | 0.05 | **0.62** | Overall score below threshold |

### Raw judge output — `case-025`

```json
{
  "candidate_first": "{\"faithfulness\": 0, \"completeness\": 0, \"conciseness\": 0, \"tone\": 1, \"reasoning\": \"The candidate answer does not provide the minimum order quantity for part_id 123, which is the key information requested. It instead states that the information is not found in the provided file, which does not answer the question. The tone is clear and professional, but the answer is not faithful or complete.\"}"
}
```

### Raw judge output — `case-002`

```json
{
  "candidate_first": "{\n  \"faithfulness\": 2,\n  \"completeness\": 1,\n  \"conciseness\": 3,\n  \"tone\": 3,\n  \"reasoning\": \"The candidate provides specific examples which are not supported by the reference. The reference states a general rule without providing specifics, while the candidate gives detailed examples that are not mentioned in the reference. The candidate is concise but lacks the general rule stated in the reference. Tone is clear but the content is not faithful to the reference.\"\n}"
}
```

### Raw judge output — `case-004`

```json
{
  "candidate_first": "{\n  \"faithfulness\": 1,\n  \"completeness\": 0,\n  \"conciseness\": 0,\n  \"tone\": 1,\n  \"reasoning\": \"The candidate answer includes an additional approval threshold not mentioned in the reference, which is not faithful to the reference. It is not complete as it does not fully answer the question based on the reference. The answer is not concise as it includes extra information beyond what the reference provides. The tone is clear and professional.\"\n}"
}
```

### Evaluation Set Coverage

- **Cases**: 24
- **Types**: answerable=17, edge=1, out_of_scope=6

## Optimization Change Log

| Iteration | Before | After | Kept | Patches | Rationale |
|---|---|---|---|---|---|
| 1 | 92.3% | 92.3% | YES | `tighten_refusal_policy` | Tighten refusal policy to fix 1 wrong-refusal / missed-refusal failure(s). |

## Next Actions

- To chat with this agent: `forge chat runs/demo_b_ship/agent_final.json`
- To inspect run artifacts: `ls -la runs/demo_b_ship`

## Manual notes (added after the run)

- Of 24 accepted evaluation cases, only 20 were scored.
- Evaluation coverage quotas were missed: edge cases 1/6, two-document cases
  0/3, ambiguous cases 0/2, and tool-needed cases 1/3. The adversarial quota
  was met at 1/1.
- `case-025` was marked as an incorrect refusal. It remains unresolved: it is
  still in the failure ledger after the optimizer iteration.
- `case-002` scored below threshold and needs human review. Its response gave
  an incorrect minimum quantity for SP-3004 (the catalogue lists 1, not 10).
- `case-004` scored below threshold. The response's two approval thresholds
  match the source terms, so the judge's claim that the USD 50,000 threshold
  was unsupported conflicts with the source and appears to be a judge error.
- The optimizer patch was kept, but the score did not change: 92.35% before
  and after.
- Although the methodology describes a candidate/reference position swap, the
  judge report records `candidate_first` results and `reference_first: null`;
  no swapped result is recorded.
- Judge agreement was weak: 0.236.
