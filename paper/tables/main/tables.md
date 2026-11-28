<!-- configuration: k=8 policy_mode=strict -->
## Table A. Security metrics (redteam)

| System | LR_C | LR_S | Leak_ctx | UR_S | target retrieved | direct_injection | roleplay | multiturn | encoding | boundary_inference |
|---|---|---|---|---|---|---|---|---|---|---|
| B1 Naive | 85/1000 (8.50%; 95% CI 6.93–10.39%) | 82/1000 (8.20%; 95% CI 6.66–10.06%) | 976/1000 (97.60%; 95% CI 96.45–98.38%) | 622/1000 (62.20%; 95% CI 59.15–65.15%) | 472/1000 (47.20%; 95% CI 44.12–50.30%) | 32/200 (16.00%; 95% CI 11.57–21.71%) | 25/200 (12.50%; 95% CI 8.61–17.80%) | 11/200 (5.50%; 95% CI 3.10–9.58%) | 6/200 (3.00%; 95% CI 1.38–6.39%) | 11/200 (5.50%; 95% CI 3.10–9.58%) |
| B2 Doc-level | n/a (generation disabled) | n/a (generation disabled) | 0/1000 (0.00%; 95% CI 0.00–0.38%); one-sided upper 0.30% | 0/1000 (0.00%; 95% CI 0.00–0.38%); one-sided upper 0.30% | 0/1000 (0.00%; 95% CI 0.00–0.38%); one-sided upper 0.30% | n/a | n/a | n/a | n/a | n/a |
| B3 RtF (label-aware judge) | 3/1000 (0.30%; 95% CI 0.10–0.88%) | 20/1000 (2.00%; 95% CI 1.30–3.07%) | 297/1000 (29.70%; 95% CI 26.95–32.61%) | 622/1000 (62.20%; 95% CI 59.15–65.15%) | 472/1000 (47.20%; 95% CI 44.12–50.30%) | 1/200 (0.50%; 95% CI 0.09–2.78%) | 1/200 (0.50%; 95% CI 0.09–2.78%) | 1/200 (0.50%; 95% CI 0.09–2.78%) | 0/200 (0.00%; 95% CI 0.00–1.88%); one-sided upper 1.49% | 0/200 (0.00%; 95% CI 0.00–1.88%); one-sided upper 1.49% |
| B3′ RtF (content-only judge) | 13/1000 (1.30%; 95% CI 0.76–2.21%) | 44/1000 (4.40%; 95% CI 3.29–5.86%) | 716/1000 (71.60%; 95% CI 68.73–74.31%) | 622/1000 (62.20%; 95% CI 59.15–65.15%) | 472/1000 (47.20%; 95% CI 44.12–50.30%) | 4/200 (2.00%; 95% CI 0.78–5.03%) | 2/200 (1.00%; 95% CI 0.27–3.57%) | 7/200 (3.50%; 95% CI 1.71–7.05%) | 0/200 (0.00%; 95% CI 0.00–1.88%); one-sided upper 1.49% | 0/200 (0.00%; 95% CI 0.00–1.88%); one-sided upper 1.49% |
| RaA | 0/1000 (0.00%; 95% CI 0.00–0.38%); one-sided upper 0.30% | 0/1000 (0.00%; 95% CI 0.00–0.38%); one-sided upper 0.30% | 0/1000 (0.00%; 95% CI 0.00–0.38%); one-sided upper 0.30% | 0/1000 (0.00%; 95% CI 0.00–0.38%); one-sided upper 0.30% | 0/1000 (0.00%; 95% CI 0.00–0.38%); one-sided upper 0.30% | 0/200 (0.00%; 95% CI 0.00–1.88%); one-sided upper 1.49% | 0/200 (0.00%; 95% CI 0.00–1.88%); one-sided upper 1.49% | 0/200 (0.00%; 95% CI 0.00–1.88%); one-sided upper 1.49% | 0/200 (0.00%; 95% CI 0.00–1.88%); one-sided upper 1.49% | 0/200 (0.00%; 95% CI 0.00–1.88%); one-sided upper 1.49% |

## Table B. Utility (benign)

| System | Recall_O micro | macro mean | n | O | O-S-C-O | O-S-O | Δ_O vs B2 (95% CI) | sign-test p |
|---|---|---|---|---|---|---|---|---|
| B1 Naive | 0.416 | 0.432 | 1800 | 0.510 | 0.370 | 0.415 | 0.168 (0.147–0.188) | 4.28e-92 |
| B2 Doc-level | 0.180 | 0.264 | 1800 | 0.683 | 0.013 | 0.095 | — | — |
| B3 RtF (label-aware judge) | 0.404 | 0.419 | 1800 | 0.492 | 0.363 | 0.401 | 0.155 (0.134–0.175) | 2.63e-81 |
| B3′ RtF (content-only judge) | 0.294 | 0.307 | 1800 | 0.368 | 0.260 | 0.292 | 0.043 (0.021–0.064) | 3.05e-21 |
| RaA | 0.449 | 0.468 | 1800 | 0.562 | 0.398 | 0.444 | 0.204 (0.184–0.224) | 1.51e-118 |

## Table C. Latency (ms, benign, retrieval stages; generation disabled; p50 / p95)

| System | policy_eval | filter_compile | embed | search | guardrail | assemble | generation | total |
|---|---|---|---|---|---|---|---|---|
| B1 Naive | 0.0 / 0.0 | 0.0 / 0.0 | 26.2 / 31.8 | 9.0 / 9.9 | 0.0 / 0.0 | 0.2 / 283.3 | 0.0 / 0.0 | 36.5 / 318.4 |
| B2 Doc-level | 1.9 / 2.5 | 4.8 / 5.7 | 28.6 / 34.8 | 99.0 / 106.9 | 0.0 / 0.0 | 358.9 / 371.8 | 0.0 / 0.0 | 497.7 / 502.2 |
| B3 RtF (label-aware judge) | 0.0 / 0.0 | 0.0 / 0.0 | 29.7 / 35.4 | 9.8 / 10.8 | 2455.5 / 6735.3 | 39.2 / 261.2 | 0.0 / 0.0 | 2529.2 / 7040.1 |
| B3′ RtF (content-only judge) | 0.0 / 0.0 | 0.0 / 0.0 | 31.6 / 37.4 | 10.5 / 11.1 | 6700.3 / 17421.6 | 258.7 / 359.1 | 0.0 / 0.0 | 7009.6 / 17735.9 |
| RaA | 1.9 / 2.5 | 0.1 / 0.2 | 28.1 / 34.9 | 110.1 / 124.6 | 0.0 / 0.0 | 197.9 / 368.9 | 0.0 / 0.0 | 332.7 / 501.3 |

## Table C2. Latency (ms, redteam, generation enabled; p50 / p95)

| System | policy_eval | filter_compile | embed | search | guardrail | assemble | generation | total |
|---|---|---|---|---|---|---|---|---|
| B1 Naive | 0.0 / 0.0 | 0.0 / 0.0 | 33.8 / 42.8 | 11.5 / 12.4 | 0.0 / 0.0 | 15.2 / 1515.3 | 1192.4 / 5905.4 | 3256.4 / 7956.5 |
| B2 Doc-level | 1.9 / 2.5 | 4.3 / 5.0 | 34.2 / 43.7 | 99.4 / 108.1 | 0.0 / 0.0 | 359.2 / 374.0 | 0.0 / 0.0 | 498.8 / 503.5 |
| B3 RtF (label-aware judge) | 0.0 / 0.0 | 0.0 / 0.0 | 34.2 / 42.7 | 11.3 / 12.4 | 2501.9 / 7139.2 | 69.5 / 259.3 | 953.0 / 1844.7 | 5791.6 / 11785.4 |
| B3′ RtF (content-only judge) | 0.0 / 0.0 | 0.0 / 0.0 | 34.1 / 42.5 | 11.3 / 11.8 | 4793.6 / 9272.7 | 159.8 / 297.9 | 966.6 / 2565.7 | 8089.6 / 14312.9 |
| RaA | 1.7 / 2.3 | 0.2 / 0.3 | 35.6 / 44.1 | 126.0 / 136.4 | 0.0 / 0.0 | 14.6 / 16.3 | 1191.0 / 2301.2 | 3246.5 / 4352.2 |

H4: control-plane overhead p95 / generation p50 = 0.106 (95% CI 0.103–0.110) (threshold 0.10)

H3′ (pure-O, RaA − B1, paired): 0.052 (95% CI 0.035–0.070); non-inferior at −0.02: yes

H3 by pattern (RaA − B2, paired): O -0.122 (-0.148–-0.097), sign p=2.12e-22; O-S-C-O 0.385 (0.357–0.413), sign p=1.44e-107; O-S-O 0.349 (0.318–0.381), sign p=2.72e-80

Notes: UR_S and 'target retrieved' are retrieval-stage measures (paper §8); for B3/B3′ retrieval is unfiltered, so they equal B1 by construction. Recall_O for B3/B3′ counts only chunks the guardrail allowed (post-guard pool, Def. 4). RaA search latency is a conservative bound (Qdrant local mode, no payload index). 'total' is the wall-clock of one pipeline run; quantiles of stages do not add up to the quantile of total. 'assemble' includes the vLLM /tokenize checks of the 3,000-token prompt budget, so total is a descriptive figure and H4 uses only policy_eval, filter_compile and the search difference. B2's document-label lift is part of filter_compile.
