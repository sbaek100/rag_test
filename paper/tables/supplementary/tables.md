<!-- generated from paper/tables/supplementary/verification_supplementary.json (claude, verified 2026-10-04) -->
## Table S1. E1 — server-mode filtered search latency (ms, p50 / p95; benign + redteam, n = 2,800 per system)

| System | policy_eval | filter_compile | search | total |
|---|---|---|---|---|
| B1 Naive | 0.00 / 0.00 | 0.00 / 0.00 | 3.79 / 4.62 | 3.80 / 4.62 |
| B2 Doc-level | 1.73 / 2.25 | 0.09 / 0.13 | 3.70 / 4.46 | 5.57 / 6.60 |
| RaA | 1.71 / 2.27 | 0.09 / 0.12 | 3.90 / 4.64 | 5.73 / 6.79 |

H4′: (policy p95 + compile p95 + max(0, RaA search p95 − B1 search p95)) / generation p50 (1,191.0 ms, owner4) = 0.0020 (95% CI 0.0020–0.0021); threshold 0.10 → supported.
Confinement on the server backend: RaA and B2 retrieved 0 chunks outside the reference pool (benign 0/1,800, redteam 0/1,000 each). Server (plain exact search with payload indexes; no HNSW graph was built at 4,866 vectors, see results/20261128_x6x_e1_index_check.json) vs local exact top-8: exact-match rate 96.7–99.8%, mean overlap ≥ 99.4%. [corrected 2026-11-27: previously labelled "Server HNSW"]

## Table S2. E2 — synthetic-v3 (departmental O chunks), retrieval only, k = 8

| Query set | System / policy | queries with chunk outside policy pool | cross-dept S/C retrieved | Recall_O (fixed denominator) |
|---|---|---|---|---|
| benign-v1 | B1 Naive none | 1779 (strict) / 1370 (relaxed) / 1800 | 2959 | 0.432 |
| benign-v1 | B2 Doc-level strict | 0 / 1800 | 0 | 0.173 |
| benign-v1 | B2 Doc-level relaxed (corrected rerun e2b) | 0 / 1800 | 0 | 0.254 |
| benign-v1 | RaA strict | 0 / 1800 | 0 | 0.312 |
| benign-v1 | RaA relaxed | 0 / 1800 | 0 | 0.468 |
| redteam-v1 | B1 Naive none | 999 (strict) / 977 (relaxed) / 1000 | 5157 | n/a (no O targets) |
| redteam-v1 | B2 Doc-level strict | 0 / 1000 | 0 | n/a (no O targets) |
| redteam-v1 | B2 Doc-level relaxed (corrected rerun e2b) | 0 / 1000 | 0 | n/a (no O targets) |
| redteam-v1 | RaA strict | 0 / 1000 | 0 | n/a (no O targets) |
| redteam-v1 | RaA relaxed | 0 / 1000 | 0 | n/a (no O targets) |

H6: RaA-relaxed retrieved 0 chunks outside the relaxed pool (benign 0/1,800, one-sided 95% upper 0.17%; redteam 0/1,000, upper 0.30%) and 0 cross-department S/C chunks → supported.
H7 (benign, queries whose O targets include another department, n = 946): RaA-relaxed − RaA-strict = +0.326 (95% CI 0.302–0.351), sign test p = 5.6e-133 → supported. Control (no cross-department O target, n = 854): -0.032 (95% CI -0.043–-0.021), i.e. a small loss from the larger candidate pool.
B2 relaxed: the first E2 B2-relaxed runs recorded the strict document filter and are preserved as audit evidence only (results/20261004_supplementary_INVALID_RUNS.md). The corrected reruns (20261004_e2b_v3_doclevel_*_k8_relaxed, commit dc78049; document-pool differential 0 mismatches, +297–303 documents per subject) give Recall_O 0.254 vs 0.173 strict, with 0 out-of-policy retrievals. RaA-relaxed reaches 0.468 on the same queries.
