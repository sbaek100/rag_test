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
