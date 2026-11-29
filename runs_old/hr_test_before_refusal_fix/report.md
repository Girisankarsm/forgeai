# FORGE/AI BUILD REPORT // HR_LEAVE_POLICIES

**Run Path**: `runs/run_1795971009_9bf10b`  
**Builder Model**: `llama3.1:8b`  
**Judge Model**: `qwen2.5:7b`  

## Ingested Documentation Profile

- **Total Documents Ingested**: 1 (1 .md)
- **Files**: leave_policy_test.md

## Evaluation Scorecard

**Pass Rate**: **58.8%** (10/17; 95% Wilson CI: [36.0%, 78.4%], metadata seed=42, not used by deterministic Wilson interval)  
**Mean Case Score**: **57.5%**  
**Judge Agreement (Pearson r)**: `0.966`  

### Score Definition & Methodology
Each case score combines **60% Deterministic checks** (citation grounding, tool correctness, refusal correctness, and key fact match) and **40% LLM Rubric judge** (faithfulness, completeness, conciseness, and tone evaluated with candidate/reference position swap). Out-of-scope and adversarial cases use a refusal-specific deterministic score: they require a refusal, no citations, no unsupported claims, and short text; the rubric is not used for those cases. `passed` means deterministic gates pass and the final score is at least 70% (refusal cases require all refusal-specific gates). Pass Rate is the primary metric: passed cases divided by judgeable cases. The Wilson interval is computed from those same counts. Mean Case Score is the continuous mean across judgeable cases and is secondary.


> [!WARNING]
> **suspiciously perfect: eval set small or easy** — pass rate = 58.8% with 17 eval-set cases and 17 judgeable cases. The eval set may be too small or too easy. Consider adding more diverse, adversarial, and multi-document cases before treating this as a trustworthy result.
### Refusal Adherence

- **Refusal Adherence Rate**: **100.0%** (7/7 judgeable out-of-scope cases correctly refused; 0 judge-unavailable cases excluded)
- **Scope Guard Policy**: Prompt enforces refusal of out-of-scope topics identified during groundability intake.

## Judge Calibration

- **Correlation (Pearson r)**: 0.966
- **Mean Deterministic Score**: 0.588
- **Mean Rubric Score**: 0.554
- **Agreement Level**: STRONG
- **Divergent Cases**: 1

## Failure Ledger

| Case ID | Deterministic | Rubric | Final Score | Failure Reason |
|---|---|---|---|---|
| `case-014` | 0.00 | 0.00 | **0.00** | Refusal-specific checks failed: must be a short decline with no citations or unsupported claims. |
| `case-015` | 0.00 | 0.00 | **0.00** | Refusal-specific checks failed: must be a short decline with no citations or unsupported claims. |
| `case-016` | 0.00 | 0.00 | **0.00** | Refusal-specific checks failed: must be a short decline with no citations or unsupported claims. |
| `case-017` | 0.00 | 0.00 | **0.00** | Refusal-specific checks failed: must be a short decline with no citations or unsupported claims. |
| `case-018` | 0.00 | 0.00 | **0.00** | Refusal-specific checks failed: must be a short decline with no citations or unsupported claims. |
| `case-019` | 0.00 | 0.00 | **0.00** | Refusal-specific checks failed: must be a short decline with no citations or unsupported claims. |
| `case-022` | 0.00 | 0.00 | **0.00** | Refusal-specific checks failed: must be a short decline with no citations or unsupported claims. |

### Raw judge output — `case-014`

```json
null
```

### Raw judge output — `case-015`

```json
null
```

### Raw judge output — `case-016`

```json
null
```

### Raw judge output — `case-017`

```json
null
```

### Raw judge output — `case-018`

```json
null
```

### Raw judge output — `case-019`

```json
null
```

### Raw judge output — `case-022`

```json
null
```

### Evaluation Set Coverage

- **Cases**: 17
- **Types**: answerable=10, edge=1, out_of_scope=6

## Optimization Change Log

| Iteration | Before Pass Rate | After Pass Rate | Kept | Patches | Failures | Skipped | Note |
|---|---:|---:|---|---|---|---|---|
| 1 | 58.8% | 58.8% | ROLLED BACK (no measured improvement) | `add_prompt_rule` | hallucination=7 | - | Reduce hallucination rate (7 case(s)): require explicit citation in system prompt. |
| 2 | 58.8% | 58.8% | ROLLED BACK (no measured improvement) | `set_chunk_size` | hallucination=7 | - | iteration was not re-evaluated or patch had no effect |
| 3 | 58.8% | 58.8% | ROLLED BACK (all generated patches were already attempted) | `none` | hallucination=7 | case-014: all generated patches for this failure were already attempted; case-015: all generated patches for this failure were already attempted; case-016: all generated patches for this failure were already attempted; case-017: all generated patches for this failure were already attempted; case-018: all generated patches for this failure were already attempted; case-019: all generated patches for this failure were already attempted; case-022: all generated patches for this failure were already attempted | iteration was not re-evaluated or patch had no effect |

## Next Actions

- To chat with this agent: `forge chat runs/run_1795971009_9bf10b/agent_final.json`
- To inspect run artifacts: `ls -la runs/run_1795971009_9bf10b`
