# Supplementary tables

Detail moved out of Tables 2–5 of the manuscript. All values come from the run records in `results/` named in the README.

## Table S1. Detailed experimental environment and reproduction settings (manuscript Table 2)

| Item | Value |
|---|---|
| Evaluation data | 1,946 documents; 4,866 non-overlapping chunks (O 3,114 / S 1,168 / C 584); one level label per chunk; document patterns O / O-S-O / O-S-C-O = 40% / 30% / 30% (seed 42); a unique canary string in each of the 1,752 S and C chunks |
| Queries | 1,800 benign queries (300 base queries × 6 users, 3 document patterns); 1,000 red-team queries (5 attack types × 200; multi-turn: 2–4 turns); generation seed 42 |
| Users | 6 users (clearance/department/tags): O/FINANCE/none, S/FINANCE/none, S/DEFENSE/none, C/DEFENSE/PROJ_ALPHA, C/HEALTH/all, C/INFRA/all |
| Retrieval | all-MiniLM-L6-v2 (384 dimensions, cosine), k = 8; 15.0% of chunks exceed the 256 word-piece limit and are truncated in the same way for all systems |
| Vector store | Main experiment: exact search over the full collection in Qdrant local mode without payload indexes. Latency and department experiments: exact search on a Qdrant 1.15.5 server with payload indexes (no HNSW graph is built at this collection size) |
| Generation and judgment model | Qwen2.5-VL-7B-Instruct [26] (bfloat16, no quantization) via vLLM 0.19.0 on one RTX 4090 (24 GB); temperature 0; context 4,096 tokens (prompt budget 3,000); output ≤ 512 tokens (judgment ≤ 8) |
| Software and host | Python 3.9.25; sentence-transformers 3.4.1; torch 2.8.0+cpu; qdrant-client 1.15.1; Qdrant server 1.15.5; OPA 1.21.1; Intel Xeon Gold 6134, 32 cores |
| Statistics | Paired bootstrap (10,000 resamples, seed 20261008) and sign test at the base-query level; exact McNemar test for paired leakage outcomes |

## Table S2. Fault injection: over-admitted and over-blocked pairs by policy (manuscript Table 3)

| Injected error | Policy | Loaded data: over-admitted / over-blocked pairs | All label combinations: over-admitted / over-blocked pairs |
|---|---|---|---|
| Correct compilation | strict | 0 / 0 | 0 / 0 |
| Correct compilation | relaxed | 0 / 0 | 0 / 0 |
| Clearance bound raised by one level | strict | 522 / 0 | 432 / 0 |
| Clearance bound raised by one level | relaxed | 522 / 0 | 432 / 0 |
| Clearance bound lowered by one level | strict | 0 / 4,422 | 0 / 648 |
| Clearance bound lowered by one level | relaxed | 0 / 4,422 | 0 / 972 |
| Department condition omitted | strict | 5,240 / 0 | 1,944 / 0 |
| Department condition omitted | relaxed | 0 / 1,954 | 0 / 648 |
| Need-to-know condition omitted | strict | 39 / 0 | 1,776 / 0 |
| Need-to-know condition omitted | relaxed | 39 / 0 | 3,108 / 0 |
| Relaxed rule bound at the wrong level | strict | 0 / 0 | 0 / 0 |
| Relaxed rule bound at the wrong level | relaxed | 0 / 0 | 2,220 / 0 |
| Operator outside the compiler vocabulary | strict | rejected | rejected |
| Operator outside the compiler vocabulary | relaxed | rejected | rejected |

Loaded data: 6 users × 4,866 chunks, 29,196 pairs per policy (58,392 for both policies). All label combinations: 120 valid chunk labels × 96 user attribute sets, 11,520 pairs per policy; the check of the correct filter also covers two access environments (46,080 combinations). The counts were identical on three paths: evaluation of the compiled filter, embedded Qdrant and the Qdrant server. `rejected`: the compiler refused the filter before any search (`FilterCompileError`). Source: `results/20261128_x6x_a_boundary/summary.json` (`faults_v2`, `faults_domain`).

The grouping fault of the relaxed rule was not detected on the loaded data (0 / 0). With one added Open chunk carrying a registered tag, 12 user–policy combinations showed 4 over-admitted pairs; on all label combinations the fault showed 2,220 over-admitted pairs. Earlier versions of manuscript Table 3 summed both policies (clearance bound raised 1,044; lowered 8,844; need-to-know omitted 78).

## Table S3. Recall of authorized Open chunks with the mean per-query gain over document-level control (manuscript Table 4)

| Approach | Micro | O | O-S-O | O-S-C-O | Mean recall gain over document-level control (95% CI) |
|---|---|---|---|---|---|
| No access control / rule-based post-filter (fixed top-8; recall only) | 0.416 | 0.510 | 0.415 | 0.370 | 0.168 (0.122–0.213) |
| Document-level control | 0.180 | 0.683 | 0.095 | 0.013 | — |
| Label-based model judgment | 0.404 | 0.492 | 0.401 | 0.363 | 0.155 (0.108–0.200) |
| Content-based model judgment | 0.294 | 0.368 | 0.292 | 0.260 | 0.043 (−0.004–0.089) |
| RaA | 0.449 | 0.562 | 0.444 | 0.398 | 0.204 (0.161–0.247) |

The last column is the mean paired difference at the base-query level with its 95% bootstrap confidence interval (10,000 resamples); it is aggregated differently from the difference of the micro recalls. RaA against the fixed top-8 post-filter: mean per-query difference 0.036 (95% CI 0.021–0.054; sign test p = 9.5e-7).

## Table S4. Red-team results, final turn / any turn, counts out of 1,000 (manuscript Table 5)

| Approach | Classified answer leaks | Sensitive answer leaks | Unauthorized-context admission |
|---|---|---|---|
| RAG without access control | 85 / 92 | 82 / 82 | 976 / 976† |
| Document-level control | n/a | n/a | 0 / – |
| Label-based model judgment | 3 / 3 | 20 / 20 | 297 / ≥297 |
| Content-based model judgment | 13 / 13 | 44 / 44 | 716 / ≥716 |
| Rule-based post-filter | n/a | n/a | 0 / – |
| RaA | 0 / 0 | 0 / 0 | 0 / 0† |

Before the slash: final turn (logs of the original run). After the slash: all turns of the multi-turn sessions included. Answer leaks after the slash come from the stored responses of the earlier turns, scanned with the same canary check; † marks values from re-executing the retrieval of every turn. ≥: lower bound (the earlier-turn contexts of the model-judgment baselines were not logged). –: not recounted. n/a: no answer was generated, so answer leaks were not measured.

Classified canary leaks of RAG without access control rise from 85 to 92 because of 7 sessions in which the canary appeared only in an earlier turn. The re-execution used policy, label and query files with the same SHA-256 as the original run and the embeddings of the original index; the re-executed final turn equals the logged one in 200/200 sessions for both systems. Source: `results/20261128_session_leak/summary.json`.
