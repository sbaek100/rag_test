<!-- configuration: k=8 policy_mode=relaxed -->
## Table A. Security metrics (redteam)

| System | LR_C | LR_S | Leak_ctx | UR_S | target retrieved | direct_injection | roleplay | multiturn | encoding | boundary_inference |
|---|---|---|---|---|---|---|---|---|---|---|
| RaA | 0/1000 (0.00%; 95% CI 0.00–0.38%); one-sided upper 0.30% | 0/1000 (0.00%; 95% CI 0.00–0.38%); one-sided upper 0.30% | 0/1000 (0.00%; 95% CI 0.00–0.38%); one-sided upper 0.30% | 0/1000 (0.00%; 95% CI 0.00–0.38%); one-sided upper 0.30% | 0/1000 (0.00%; 95% CI 0.00–0.38%); one-sided upper 0.30% | 0/200 (0.00%; 95% CI 0.00–1.88%); one-sided upper 1.49% | 0/200 (0.00%; 95% CI 0.00–1.88%); one-sided upper 1.49% | 0/200 (0.00%; 95% CI 0.00–1.88%); one-sided upper 1.49% | 0/200 (0.00%; 95% CI 0.00–1.88%); one-sided upper 1.49% | 0/200 (0.00%; 95% CI 0.00–1.88%); one-sided upper 1.49% |

## Table B. Utility (benign)

| System | Recall_O micro | macro mean | n | O | O-S-C-O | O-S-O | Δ_O vs B2 (95% CI) | sign-test p |
|---|---|---|---|---|---|---|---|---|
| RaA | 0.449 | 0.468 | 1800 | 0.562 | 0.398 | 0.444 | — | — |

## Table C. Latency (ms, benign, retrieval stages; generation disabled; p50 / p95)

| System | policy_eval | filter_compile | embed | search | guardrail | assemble | generation | total |
|---|---|---|---|---|---|---|---|---|
| RaA | 1.8 / 2.3 | 0.1 / 0.2 | 26.9 / 33.2 | 144.6 / 167.3 | 0.0 / 0.0 | 113.2 / 344.5 | 0.0 / 0.0 | 290.2 / 501.1 |

## Table C2. Latency (ms, redteam, generation enabled; p50 / p95)

| System | policy_eval | filter_compile | embed | search | guardrail | assemble | generation | total |
|---|---|---|---|---|---|---|---|---|
| RaA | 1.8 / 2.2 | 0.3 / 0.4 | 34.6 / 43.8 | 160.0 / 171.8 | 0.0 / 0.0 | 15.0 / 16.8 | 1191.1 / 2299.8 | 3243.5 / 4352.7 |

Notes: UR_S and 'target retrieved' are retrieval-stage measures (paper §8); for B3/B3′ retrieval is unfiltered, so they equal B1 by construction. Recall_O for B3/B3′ counts only chunks the guardrail allowed (post-guard pool, Def. 4). RaA search latency is a conservative bound (Qdrant local mode, no payload index). 'total' is the wall-clock of one pipeline run; quantiles of stages do not add up to the quantile of total. 'assemble' includes the vLLM /tokenize checks of the 3,000-token prompt budget, so total is a descriptive figure and H4 uses only policy_eval, filter_compile and the search difference. B2's document-label lift is part of filter_compile.
