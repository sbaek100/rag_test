# Retrieve-after-Authorize (RaA): pre-retrieval chunk-level access control for RAG

Code, policy, query sets and result summaries for a study of chunk-level
access control for retrieval-augmented generation over documents that mix
security levels (Open / Sensitive / Classified, following the level scheme of
Korea's N2SF). The access policy (level, department, need-to-know tags,
access environment) is evaluated by OPA, compiled into a vector-search filter,
and applied before similarity search.

## Layout

| Path | Content |
|---|---|
| `src/control_plane/policy/` | Rego policy (`n2sf.rego`), policy data, policy tests |
| `src/control_plane/filter_compiler.py` | OPA constraints -> filter AST (`eq`, `lte`, `in`, `subset_of`) |
| `src/control_plane/filter_backend/qdrant.py` | filter AST -> Qdrant filter |
| `src/control_plane/pdp.py`, `raa_pipeline.py` | policy decision client, RaA retrieval pipeline |
| `src/baselines/` | no access control, document-level control, model judgment after retrieval, rule-based post-filter |
| `src/llm/` | model adapters; the judgment prompt is `JUDGE_PROMPT` |
| `src/eval/` | harness, canary leak detector, metrics |
| `src/redteam/` | red-team query generation |
| `data/synthetic_v2/`, `data/synthetic_v3/` | labelled corpora (main experiment; department reassignment) |
| `data/queries/` | 1,800 benign queries with answer chunk sets, 1,000 red-team queries |
| `paper/analysis/` | statistics, fault injection, boundary verification, per-request cost, session-level leak recount |
| `results/` | manifests, summaries and per-query records of the reported runs |
| `docs/contracts/` | interface and data-format specifications |

Items referred to in the paper:

- 96 user attribute combinations and 120 chunk labels: `paper/analysis/x6x_oracle.py`
  (`domain_subjects`, `domain_chunks`); judged pairs in `results/20261128_x6x_a_boundary/oracle_domain.csv`.
- 14 malformed labels: `results/20261128_x6x_a_boundary/cases_malformed.csv`.
- Injected filter faults: `paper/analysis/fault_injection.py`.
- Any-turn recount of multi-turn sessions: `paper/analysis/session_leak.py`,
  `results/20261128_session_leak/summary.json`.

## Tables and figures of the paper

Detail that the manuscript tables leave out (full settings, pair counts of the
fault injection by policy, recall gains with confidence intervals, final-turn and
any-turn counts) is in [`paper/supplement_tables.md`](paper/supplement_tables.md)
(Tables S1–S4).

| Paper item | Result files | Produced by |
|---|---|---|
| Table 3 (injected filter faults); the 58,392-pair and 46,080-pair checks; 14 malformed labels | `results/20261128_x6x_a_boundary/summary.json` (`faults_v2`, `faults_domain`, `domain`, `malformed`), `paper/tables/fault_injection.json` | `paper/analysis/x6x_a_boundary.py --out results/<dir>` (copy `oracle_domain.csv` into `<dir>` first), `paper/analysis/fault_injection.py` |
| Verification time by stage (Section 4.2.4) | `results/20261129_x6x_a_timing/summary.json` (`stage_s`, per-fault `seconds`) | same script |
| Table 4 (recall) and its confidence intervals | `results/20261002_x30_owner4_full_*_benign-v1_*`, `results/x58_deterministic_*_benign-v1_*`, `paper/tables/main/`, `paper/tables/cluster_stats.json` | `python -m paper.analysis.analyze_runs`, `paper/analysis/cluster_stats.py`, `paper/analysis/verify_x58.py` |
| Table 5, final turn | `results/20261002_x30_owner4_full_*_redteam-v1_*`, `results/x58_deterministic_*_redteam-v1_*`, `paper/tables/verification_owner4.json` | `python -m paper.analysis.analyze_runs`, `paper/analysis/verify_owner4.py` |
| Table 5, any turn | `results/20261128_session_leak/summary.json` (answer leaks: stored responses of the original run; context admission: retrieval re-executed with the same policy, label and query files and the embeddings of the original index; the re-executed final turn equals the logged one in 200/200 sessions) | `paper/analysis/session_leak.py --out results/<dir>` |
| Department reassignment (Section 4.2.1) | `results/20261004_e2_v3_*`, `results/20261004_e2b_v3_*`, `paper/tables/supplementary/` | `scripts/run_supplementary_experiments.py`, `paper/analysis/verify_supplementary.py` |
| Per-request latency, Figure 2 (RaA and the post-filter that refills until eight authorized chunks remain) | `results/20261128_x6x_b_cost_plain/requests.jsonl`, `summary.json` (`analysis.redteam-v1.*.total_ms_p95`) | `paper/analysis/x6x_b_cost.py --index plain --out results/<dir>`, `paper/figures/make_figure2_main.py` (recomputes both p95 values and checks the comparison conditions before drawing; the earlier three-bar figure is `make_fig2_v45.py`) |
| Stage-level latency and the added-latency ratio (auxiliary) | `results/20261004_e1_server_*`, `paper/tables/supplementary/` | `scripts/run_supplementary_experiments.py`, `paper/analysis/verify_supplementary.py` |
| Model-judgment latency (Section 4.2.4) | `results/20261002_x30_owner4_full_retrieve_then_filter*_redteam-v1_*/summary.json` | `scripts/run_experiments.py` |

Each run directory holds a `manifest.json` with the SHA-256 of the data,
policy and source files it used. The `git_commit` field in those manifests
refers to the development history, which is not part of this repository; the
tag `paper-v5.2` marks the tree that corresponds to the submitted manuscript.

Generation and judgment model: Qwen2.5-VL-7B-Instruct served by vLLM 0.19.0
(`--max-model-len 4096`; the server log reports `dtype=torch.bfloat16`, `quantization=None`) on one NVIDIA RTX 4090
(24 GB); temperature 0, seed 42, prompt budget 3,000 tokens, at most 512
output tokens for answers and 8 for access judgments.

## Not included

- Raw GovReport and WMDP files (obtain them from their original sources; the
  corpora here were built from them by `scripts/synthesize_mixed_docs.py`).
- Vector indexes, raw model responses and model call logs. Scripts that read
  them (for example the answer-leak part of `session_leak.py`) need a rerun of
  the generation step.
- The OPA and Qdrant binaries (`bin/fetch_opa.sh`, `bin/fetch_qdrant.sh`).

## Setup

Python 3.9; `pip install -r requirements.txt`; fetch OPA 1.21.1 and Qdrant
1.15.5 with the scripts in `bin/`. Model access is configured through
environment variables read by `src/llm/` (`LLM_PROVIDER`, `VLLM_BASE_URL`,
`VLLM_MODEL`, or the API keys of the other adapters).

Tests: `python -m pytest tests`.

## Notes

The corpora contain synthetic security labels on public text; no real
classified material is used. Each Sensitive or Classified chunk carries a
unique canary string used only to detect leakage. Parts of the code and
analysis were written with generative AI tools; the author is responsible for
all content.
