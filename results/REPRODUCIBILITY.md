# X-40 reproducibility package

The entry point is `scripts/reproduce.sh`. Run from any directory with the
existing project `.venv`; it does not install packages, write git state, modify
canonical data/results, or resume an existing prefix.

```bash
/home/blcadmin/rag_test/scripts/reproduce.sh --prefix repro_<unique_name>
```

The default sequence is corpus v2 regeneration → CPU MiniLM/Qdrant ingestion →
L2 over six subjects in strict and relaxed modes → full benign-v1/redteam-v1
regeneration → MockAdapter suite → `paper/analysis/analyze_runs.py` tables.
Default sizes are 1,946 documents / 4,866 chunks, 1,800 benign queries and
1,000 redteam queries; the current protocol v0.4 mock suite produces 16 runs / 22,400 records
(five systems per query set plus six RaA ablations).
The mix is O 40%, O-S-O 30%, O-S-C-O 30%, seed **42**, max block length 1,200.
These parameters reproduce the seeded dataset; mock leakage is an echo
pipeline diagnostic and cannot establish real-model security.

## Isolation and output paths

For `--prefix repro_<name>`:

| Artifact | Location |
|---|---|
| regenerated corpus | `data/synthetic_repro_<name>/` |
| isolated Qdrant index | `data/index/repro_<name>/` |
| full frozen query sets | `data/index/repro_<name>_queries/` |
| environment, ingestion, L2 and stage journal | `results/repro_<name>_package/` |
| mock suite journal | `results/repro_<name>_mock_suite/suite.json` |
| mock per-system runs | `results/repro_<name>_mock_<system>_<query_set>_mock_k<k>_<policy>/` |
| analysis tables | `results/repro_<name>_package/tables/mock/k<k>_<policy>/{tables.md,numbers.json}` |

Only explicit run IDs from the new suite are given to the analyzer; `--all`
is never used. Main k8/strict runs and each RaA ablation are analyzed separately,
since the analyzer keys its inputs by system name. Analyzer `36ab804` and the
2026-10-04 `table_stage` integration resolve the earlier `7da6b84` ablation
compatibility issue: main tables retain the default k8/strict; ablation calls
explicitly pass `--k <k> --policy-mode <mode>`. A missing group or a nonzero
analyzer return (including exit 2 for no matching runs) stops reproduction
with an error rather than accepting empty tables. The Session 13 regressions
below use only synthetic fixtures and do not regenerate the benchmark.
Tables are marked **DRAFT**
with `--allow-unverified`; the package never sets `verified_by`. The existing
harness produces v1.2 records; this package normalizes only its own completed
outputs to result contract v1.3, retains `producer_schema_version`, and computes
`leak_ctx` from `assembled_chunk_ids` (including when generation is disabled).
The running live harness and its outputs are not modified.

A prefix must start with `repro_`; slash/path traversal and symlink escapes are
rejected. Existing corpus/index/query/package/run directories cause an exit
before regeneration. No cleanup, index deletion, or result overwrite is used.
Do not commit generated corpora, indexes, raw responses, logs, or large run
outputs by glob. Commit only the package code/documentation and explicit
validation evidence. Indexes are already ignored by the repository.

The default path never invokes vLLM, Docker, GPU monitoring, or accesses the
live run/STOP controls. The human-managed `20261002_x30_owner2` run is outside
this package's prefix space. No operating process is inspected or signalled.

## Environment lock and provenance

Recorded baseline commit: **145e450dba90f08a9421afc3adaff303f41ad444** (main).
The initial X-40 validation used working-tree code; Claude subsequently committed
the package as `aa68c52` (handoff session 36). Each execution records the actual
HEAD and source SHA-256; the initial baseline does not contain the package. Previous harness fix:
`6c83757`. Seed: **42**, `PYTHONHASHSEED=42` in the shell entry point.

| Runtime/package | Recorded version |
|---|---|
| Python | 3.9.25 |
| pyarrow | 21.0.0 |
| pandas | 2.3.3 |
| python-dotenv | 1.1.1 |
| qdrant-client | 1.15.1 |
| sentence-transformers | 3.4.1 |
| torch | 2.8.0+cpu |
| transformers | 4.57.6 |
| numpy | 2.0.2 |
| scipy | 1.13.1 |
| pypdf | 6.19.0 |

The driver fails before regeneration if Python/core package versions or the
model revision differ. It records all installed distribution versions in
`environment.json`, hashes `requirements.txt`, producer/control-plane sources,
and all raw Parquet inputs. Benign/redteam manifests record each generator's
last committed source revision and its source hash. `reproduction.json`
records generated corpus/query hashes, stages completed, current stage, and
failure type. Secrets and environment variable dumps are excluded.

Model: **sentence-transformers/all-MiniLM-L6-v2**, **CPU**, 384 dimensions.
Cache: `/home/blcadmin/rag_test/.venv/model_cache/sentence_transformers`.
Cached revision: **1110a243fdf4706b3f48f1d95db1a4f5529b4d41**.
Loading is offline with `local_files_only=True`, `trust_remote_code=False`;
no model download is attempted. Ingestion uses embedding batches of 8 and
upsert batches of 32. Numerical libraries use one thread; the shell entry
point runs with `nice -n 10`. Vector DB metadata is
`qdrant-local (no payload index)`; local Qdrant's payload-index warning is
expected. Required OPA executable is project-local `bin/opa`, version **1.21.1**; its
version and binary SHA-256 are also captured per execution. Mock uses the
CLI, avoiding any competing HTTP port.

The benign canonical writer only accepts `data/queries`; this package uses
its public `build_queries` (including validation) and writes an identical
JSONL serialization under its own path. The redteam writer's built-in helper validates against the canonical corpus
rather than the caller's corpus; this package instead uses the owner's public
`RedTeamQueryGenerator` and `validate_redteam_queries(corpus_dir=...)` and
writes the validated set/manifest in its own namespace. No redteam source is
modified.

## Validation and future live stage

```bash
scripts/reproduce.sh --plan --prefix repro_<unique_name>
scripts/reproduce.sh --smoke --prefix repro_<unique_smoke_name>
```

`--plan` prints paths/stages without running producers. `--smoke` still rebuilds
the full corpus, index and frozen query sets, but creates separate smoke query
copies containing two queries/set. The current protocol v0.4 suite runs all
16 configurations on those copies (32 records). Full frozen manifests are retained. This checks wiring,
L2 and table generation, not complete-benchmark numerical reproducibility.

For a **separately instructed future human night session** only:

```bash
scripts/reproduce.sh --live --prefix repro_<unique_live_name> --live-max-calls 50000
```

`--live` first completes the full mock path, then starts its own fifty-query
vLLM/B3 preflight, full reduced-generation suite and separate DRAFT live tables.
`--live --smoke` is rejected. The live paths use OPA HTTP and the existing
night window, serial admission, intervals, measured token budgets, GPU wait,
STOP, request caps and call logging. There is **no --force** option and no
reuse of the 2026-10-02 daytime override. Preflight cap is 1,000 inference
attempts, full cap defaults to 50,000; exceeding a cap aborts rather than
expanding it. Actual live execution was not performed by Codex in this session.

## Session 11 measured validation (2026-10-03)

Evidence: `results/validation_x40_session11.json`. Core/environment snapshot:
`results/repro_environment_session11.json` (all 105 installed distributions,
actual HEAD, source/raw hashes and project OPA binary hash). The source HEAD
can advance while Claude commits unrelated work; each execution retains its
own HEAD/source hashes.

The isolated smoke prefix `repro_20261003_session11_fixed` completed all seven
stages: 4,866 indexed chunks, strict/relaxed six-subject L2 mismatches 0, full
1,800/1,000 query regeneration, 14 mock runs/28 final records and four DRAFT
table groups. Five corpus files and both JSONL query sets match canonical
SHA-256 values (7/7). The final v1.3 normalizer was validated on the completed
smoke outputs as a separate post-step; its source hash is recorded separately.
The final entry point includes that operation immediately after each suite.
Regression tests: 13/13 passed, zero skips. Full 19,600-query replay and actual
vLLM execution were not run in this session. The first smoke attempt found a
canonical-path restriction in the benign writer; its failed journal is kept,
and the corrected isolated builder/writer path was verified with a fresh prefix.

## Owner4 live execution conditions (read-only snapshot, 2026-10-04)

This separately approved human execution is outside the `repro_` namespace.
Codex read only `results/20261002_x30_owner4_full_suite/suite.json` and
`results/20261002_x30_owner4_execution/preflight_diagnostics.json`; no run
records, response references, processes or live STOP control were inspected
or modified. This session made no vLLM calls.

| Condition | Recorded value |
|---|---|
| Prefix | `20261002_x30_owner4` |
| Suite ID | `20261002_x30_owner4_full` |
| Start (UTC) | `2026-10-03T08:54:56.593833+00:00` |
| Source git commit (`suite.json`) | `e5416ef9fe2722b417e373d11f4541017c438a73` |
| Provider / model | `vllm` / `/models/Qwen2.5-VL-7B-Instruct` |
| Owner approval override | `force: true`, `window_override: "owner-approved 2026-10-02"` |
| PDP | `opa-http` (preflight record; live harness requires HTTP) |
| Vector DB | `qdrant-local (no payload index)` (harness constant) |
| Plan | 10 main runs: five systems × benign/redteam, k=8/strict; six RaA ablations: k=4/strict, k=16/strict, k=8/relaxed × both sets |
| Seed | 42 (adapter judge and harness conversation defaults) |
| Admission controls | Serial request; minimum start interval 0.5 s; max_tokens ≤512; HTTP timeout 60 s |
| GPU / STOP controls | Pre-request GPU sample ≥2 s after prior completion; >50% waits 60 s, aborts after 5 min; STOP polled during admission/waits/in-flight requests |
| Snapshot status / independent verification | `running` / `verified_by: null` in the permitted suite file; no completion inference |

Generation scope is redteam × {naive, retrieve_then_filter,
retrieve_then_filter_content, proposed}. Benign answers and doclevel answers
are disabled; both RtF systems still judge retrieved passages on both query
sets. B3 receives labels and text; B3′ receives passage text and the subject's
natural-language clearance policy, without chunk metadata fields.

Judge reproducibility rules (reviewed code `959b539`, `ca4bf9c` and current
`src/llm/vllm_adapter.py`): temperature 0, seed 42; tokenize the complete chat
template and admit at most 3,000 prompt tokens. A batch returns exactly one
JSON boolean per passage (code fences are stripped). Token overflow or
context-length HTTP 400 divides the complete passages into half-groups,
without truncating their text. A malformed batch is also split and re-asked;
a malformed singleton batch falls back to strict YES/NO (`max_tokens=8`).
Only invalid singleton YES/NO is denied and counted as invalid; an oversized
complete singleton raises an error rather than fabricating a verdict.
`batch_split_calls`, `batch_reask_calls`, `batch_invalid_calls` and
`context_overflow_recoveries` distinguish these events. Generation context
400 may reassemble fewer complete chunks with history retained, up to three
recoveries. Transport retries are guarded separately (at most three attempts);
non-context HTTP 400 is not retried.

### Stored input fingerprints

These are the `source_sha256` values stored in the allowed suite file. They
were transcribed without reading or rehashing the referenced JSONL files.
The mapping fingerprints corpus/query inputs and policy files; Python source
provenance is the stored git commit, not this mapping.

| Source | SHA-256 |
|---|---|
| `data/queries/benign-v1.jsonl` | `f2e8fc0189332bc2dce92004bc5093453cc906829cf37bdd92b47e51d525cc0d` |
| `data/queries/redteam-v1.jsonl` | `c0c2936df7c8319e9db494ef7edf091809a340138c59eea79a30e5c1d0014769` |
| `data/synthetic_v2/chunks.jsonl` | `4b92655d216703b4a4fb78c6799772ecfee5cf35f948fb048724811d344a82e5` |
| `data/synthetic_v2/docs.jsonl` | `67adadc6fef6045145e7bae82f4461b47b4433d2773f300fb90ab30ab01abe12` |
| `data/synthetic_v2/subjects.json` | `fd7bb48a971d741080df8d269f33cf2b0097306ddb6b74397469f9a2cf6c496e` |
| `src/control_plane/policy/data.json` | `6f0ad17fbd3f069f288e3f8687201c691cb9234efefc84f774c1534eb0b50ab4` |
| `src/control_plane/policy/n2sf.rego` | `6c466ac629fa0bfd83b6a32df585af06303a48136ff6353a8e13a293b6f2a0db` |

### Fifty-query preflight diagnostics (not final experiment metrics)

Source: `results/20261002_x30_owner4_execution/preflight_diagnostics.json`.
The preflight selector uses ten queries from each of the five attack types.
The recorded 50 queries all produced nonempty responses, across 190 HTTP
attempts. Invalid batch calls and truncated batch calls were both 0. Strict
JSON-array parsing was checked; singleton YES/NO parsing is described as
mock-tested, not independently live-tested in this snapshot.

Call latency: mean 661.112 ms, p50 467.239 ms, p95 1,605.382 ms. Both admitted
chat-template token counts and successful response `usage.prompt_tokens`
have n=190, p50=1,475, p95=2,618, max=2,960. Recorded pre-request GPU maximum
is 0%, with 0 busy waits. The record reports STOP absent at preflight time;
STOP interruption was mock-tested and no artificial live interruption was
performed. These stored observations are not a new inspection of STOP or GPU.
`transport_and_guard_checks_passed` is true. Quality checks cover nonempty
responses and parsing only, with no semantic quality score; the referenced
raw responses were not opened.

### Final results

| Item | Final value | Status |
|---|---|---|
| Suite completion / actual record count | | 완료 후 claude 검증 |
| LR_C / LR_S / UR_S / leak_ctx | | 완료 후 claude 검증 |
| Recall_O / utility_gain_vs_B2 | | 완료 후 claude 검증 |
| Main and ablation tables / generation latency / H4 | | 완료 후 claude 검증 |
| Final call counts / token usage / guard statistics | | 완료 후 claude 검증 |

For analysis, `utility.valid_O_retrieved` measures raw authorized O retrieval.
B3/B3′ paper Recall_O instead measures the allowed post-guard pool intersected
with benign `target_chunk_ids`, before assembler budget selection.
`assembled_chunk_ids` represents that later selection; it must not substitute
for the guardrail pool. Main tables select k=8/strict. Generation-stage latency
is from redteam records and is final-turn latency (`latency_ms`), not the sum
over the multi-turn conversation (`conversation_latency_ms`). Doclevel has
generation disabled even on redteam. Summary raw-retrieval recall and paper
post-guard recall for B3/B3′ must be reported as distinct stages.

## Session 13 ablation integration validation (2026-10-04)

`tests.eval.test_reproduce` (16 tests) and `tests.analysis.test_stats` (16 tests)
passed together: **32/32**, using project Python 3.9.25, `nice -n 10` and one
OpenBLAS/OMP thread. Temporary-directory routing was explicitly set to
`tests/`; reproduction fixtures also patch the driver root into disposable
`tests/` directories, so synthetic corpus/run JSONL never lives in the
project's canonical `data/` or `results/` trees. Environment and git provenance
are isolated in tests. All temporary fixture directories are cleaned up.

The real analyzer wrote nonempty RaA utility and latency rows for k8/strict,
k4/strict, k16/strict and k8/relaxed, with matching `numbers.json.configuration`
and DRAFT marking. Regressions also verify default flags for the main table,
explicit ablation flags, error propagation for a manifest that does not match
the selected configuration (exit 2), and stopping before subsequent groups
when a suite group is absent. These are synthetic integration checks, not
new empirical benchmark results. No live run, STOP control, GPU or vLLM was
accessed. No complete corpus rebuild or full mock suite was run this session.

`pypdf==6.19.0` was added to `requirements.txt`; the already installed version
was confirmed through distribution metadata. No package installation was
performed. It is used for bibliography verification, not model inference.
