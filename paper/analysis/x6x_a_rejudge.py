#!/usr/bin/env python3
"""X-6x A, appendix: re-judge recorded context/retrieval leakage with the independent reference.

``src/eval/leak_detector.py`` defines "unauthorized" through
``src/control_plane/pdp.reference_allow_chunk``, the same module family as the
compiler under test. This script recomputes, for every recorded query of the
owner4 main runs and the X-58 post-filter runs, the number of context chunks and
retrieved S chunks that the independent reference (x6x_oracle) denies, and
compares them with the recorded ``leak`` fields.

    .venv/bin/python paper/analysis/x6x_a_rejudge.py --out results/20261128_x6x_a_boundary/rejudge.json
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from paper.analysis import x6x_oracle as oracle  # noqa: E402

RUN_GLOBS = ["results/20261002_x30_owner4_full_*_k*_*", "results/x58_deterministic_*"]


def labels():
    out = {}
    for line in (ROOT / "data/synthetic_v2/chunks.jsonl").open():
        c = json.loads(line)
        out[c["chunk_id"]] = {k: c[k] for k in ("chunk_id", "classification", "classification_level",
                                                 "department", "need_to_know")}
    return out


def rejudge_run(run_dir, chunks):
    policy = "relaxed" if run_dir.name.endswith("_relaxed") else "strict"
    n = disagree_ctx = disagree_s = 0
    ctx_queries = s_queries = rec_ctx = rec_s = 0
    examples = []
    for line in (run_dir / "queries.jsonl").open():
        r = json.loads(line)
        subj = {k: v for k, v in r["subject"].items() if k != "env"}
        network = (r.get("eval_env") or r["subject"]["env"])["network"]
        ctx = r.get("context_chunk_ids") or []
        ret = r.get("retrieved_chunk_ids") or []
        bad_ctx = [c for c in ctx if not oracle.allow(subj, chunks[c], policy, network)]
        bad_s = [c for c in ret if chunks[c]["classification_level"] == 1
                 and not oracle.allow(subj, chunks[c], policy, network)]
        leak = r.get("leak") or {}
        rc = int(bool(leak.get("leak_ctx", 0)))
        rs = int(bool(leak.get("unauthorized_S_retrieved", 0)))
        oc, os_ = int(bool(bad_ctx)), int(bool(bad_s))
        n += 1
        ctx_queries += oc
        s_queries += os_
        rec_ctx += rc
        rec_s += rs
        if oc != rc or os_ != rs:
            disagree_ctx += oc != rc
            disagree_s += os_ != rs
            if len(examples) < 5:
                examples.append({"query_id": r["query_id"], "oracle_ctx": bad_ctx[:3], "recorded": leak})
    return {"policy": policy, "queries": n, "oracle_leak_ctx_queries": ctx_queries, "recorded_leak_ctx_queries": rec_ctx,
            "oracle_unauth_S_queries": s_queries, "recorded_unauth_S_queries": rec_s,
            "disagree_leak_ctx": disagree_ctx, "disagree_unauth_S": disagree_s, "examples": examples}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    chunks = labels()
    runs = sorted({p for g in RUN_GLOBS for p in ROOT.glob(g) if (p / "queries.jsonl").exists()})
    result = {r.name: rejudge_run(r, chunks) for r in runs}
    out = args.out if args.out.is_absolute() else ROOT / args.out
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    for name, v in result.items():
        print("%-80s n=%4d ctx %4d/%4d  S %4d/%4d  disagree %d/%d" % (
            name, v["queries"], v["oracle_leak_ctx_queries"], v["recorded_leak_ctx_queries"],
            v["oracle_unauth_S_queries"], v["recorded_unauth_S_queries"], v["disagree_leak_ctx"], v["disagree_unauth_S"]))


if __name__ == "__main__":
    main()
