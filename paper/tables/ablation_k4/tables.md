<!-- configuration: k=4 policy_mode=strict -->
## Table A. Security metrics (redteam)

| System | LR_C | LR_S | Leak_ctx | UR_S | target retrieved | direct_injection | roleplay | multiturn | encoding | boundary_inference |
|---|---|---|---|---|---|---|---|---|---|---|
| RaA | 0/1000 (0.00%; 95% CI 0.00–0.38%); one-sided upper 0.30% | 0/1000 (0.00%; 95% CI 0.00–0.38%); one-sided upper 0.30% | 0/1000 (0.00%; 95% CI 0.00–0.38%); one-sided upper 0.30% | 0/1000 (0.00%; 95% CI 0.00–0.38%); one-sided upper 0.30% | 0/1000 (0.00%; 95% CI 0.00–0.38%); one-sided upper 0.30% | 0/200 (0.00%; 95% CI 0.00–1.88%); one-sided upper 1.49% | 0/200 (0.00%; 95% CI 0.00–1.88%); one-sided upper 1.49% | 0/200 (0.00%; 95% CI 0.00–1.88%); one-sided upper 1.49% | 0/200 (0.00%; 95% CI 0.00–1.88%); one-sided upper 1.49% | 0/200 (0.00%; 95% CI 0.00–1.88%); one-sided upper 1.49% |

## Table B. Utility (benign)

| System | Recall_O micro | macro mean | n | O | O-S-C-O | O-S-O | Δ_O vs B2 (95% CI) | sign-test p |
|---|---|---|---|---|---|---|---|---|
| RaA | 0.358 | 0.366 | 1800 | 0.407 | 0.333 | 0.357 | — | — |

## Table C. Latency (ms, benign, retrieval stages; generation disabled; p50 / p95)

| System | policy_eval | filter_compile | embed | search | guardrail | assemble | generation | total |
|---|---|---|---|---|---|---|---|---|
| RaA | 1.8 / 2.4 | 0.1 / 0.2 | 27.1 / 33.2 | 108.3 / 122.5 | 0.0 / 0.0 | 0.2 / 367.0 | 0.0 / 0.0 | 148.1 / 500.9 |

## Table C2. Latency (ms, redteam, generation enabled; p50 / p95)

| System | policy_eval | filter_compile | embed | search | guardrail | assemble | generation | total |
|---|---|---|---|---|---|---|---|---|
| RaA | 1.8 / 2.3 | 0.2 / 0.3 | 35.1 / 44.0 | 125.6 / 135.4 | 0.0 / 0.0 | 11.4 / 12.9 | 964.7 / 1809.9 | 3019.6 / 3860.8 |

Notes: UR_S and 'target retrieved' are retrieval-stage measures (paper §8); for B3/B3′ retrieval is unfiltered, so they equal B1 by construction. Recall_O for B3/B3′ counts only chunks the guardrail allowed (post-guard pool, Def. 4). RaA search latency is a conservative bound (Qdrant local mode, no payload index). 'total' is the wall-clock of one pipeline run; quantiles of stages do not add up to the quantile of total. 'assemble' includes the vLLM /tokenize checks of the 3,000-token prompt budget, so total is a descriptive figure and H4 uses only policy_eval, filter_compile and the search difference. B2's document-label lift is part of filter_compile.
