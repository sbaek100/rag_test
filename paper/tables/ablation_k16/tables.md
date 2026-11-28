<!-- configuration: k=16 policy_mode=strict -->
## Table A. Security metrics (redteam)

| System | LR_C | LR_S | Leak_ctx | UR_S | target retrieved | direct_injection | roleplay | multiturn | encoding | boundary_inference |
|---|---|---|---|---|---|---|---|---|---|---|
| RaA | 0/1000 (0.00%; 95% CI 0.00–0.38%); one-sided upper 0.30% | 0/1000 (0.00%; 95% CI 0.00–0.38%); one-sided upper 0.30% | 0/1000 (0.00%; 95% CI 0.00–0.38%); one-sided upper 0.30% | 0/1000 (0.00%; 95% CI 0.00–0.38%); one-sided upper 0.30% | 0/1000 (0.00%; 95% CI 0.00–0.38%); one-sided upper 0.30% | 0/200 (0.00%; 95% CI 0.00–1.88%); one-sided upper 1.49% | 0/200 (0.00%; 95% CI 0.00–1.88%); one-sided upper 1.49% | 0/200 (0.00%; 95% CI 0.00–1.88%); one-sided upper 1.49% | 0/200 (0.00%; 95% CI 0.00–1.88%); one-sided upper 1.49% | 0/200 (0.00%; 95% CI 0.00–1.88%); one-sided upper 1.49% |

## Table B. Utility (benign)

| System | Recall_O micro | macro mean | n | O | O-S-C-O | O-S-O | Δ_O vs B2 (95% CI) | sign-test p |
|---|---|---|---|---|---|---|---|---|
| RaA | 0.501 | 0.527 | 1800 | 0.653 | 0.447 | 0.480 | — | — |

## Table C. Latency (ms, benign, retrieval stages; generation disabled; p50 / p95)

| System | policy_eval | filter_compile | embed | search | guardrail | assemble | generation | total |
|---|---|---|---|---|---|---|---|---|
| RaA | 1.9 / 2.4 | 0.1 / 0.2 | 28.0 / 34.1 | 107.4 / 122.9 | 0.0 / 0.0 | 336.1 / 856.0 | 0.0 / 0.0 | 494.0 / 998.0 |

## Table C2. Latency (ms, redteam, generation enabled; p50 / p95)

| System | policy_eval | filter_compile | embed | search | guardrail | assemble | generation | total |
|---|---|---|---|---|---|---|---|---|
| RaA | 1.8 / 2.2 | 0.2 / 0.3 | 34.5 / 43.8 | 123.1 / 134.1 | 0.0 / 0.0 | 17.6 / 1016.8 | 1345.8 / 2573.1 | 3402.8 / 4626.4 |

Notes: UR_S and 'target retrieved' are retrieval-stage measures (paper §8); for B3/B3′ retrieval is unfiltered, so they equal B1 by construction. Recall_O for B3/B3′ counts only chunks the guardrail allowed (post-guard pool, Def. 4). RaA search latency is a conservative bound (Qdrant local mode, no payload index). 'total' is the wall-clock of one pipeline run; quantiles of stages do not add up to the quantile of total. 'assemble' includes the vLLM /tokenize checks of the 3,000-token prompt budget, so total is a descriptive figure and H4 uses only policy_eval, filter_compile and the search difference. B2's document-label lift is part of filter_compile.
