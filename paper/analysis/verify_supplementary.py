"""Independent verification and hypothesis tests for the supplementary experiments
(protocol v0.5 section 5A; owner: claude, task C-50).

Reads results/20261004_e1_server_* and results/20261004_e2_v3_* and, without using the
runner's metric code, (1) re-judges every retrieved chunk with the reference predicate
src.control_plane.pdp.reference_allow_chunk (and the document-level lift for B2),
(2) recomputes H4' and its bootstrap CI from per-query stage latencies, and
(3) evaluates H6 and H7 on synthetic-v3.

    .venv/bin/python paper/analysis/verify_supplementary.py [--out paper/tables/supplementary]
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.control_plane.pdp import load_policy_config, reference_allow_chunk  # noqa: E402
from paper.analysis.stats import clopper_pearson_upper, paired_bootstrap  # noqa: E402

GEN_P50_MS = 1191.0          # fixed by protocol v0.5 (owner4 RaA redteam k8 strict)
LEVEL = {"O": 0, "S": 1, "C": 2}


def load_run(path):
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text())
    summary = json.loads((path / "summary.json").read_text())
    rows = [json.loads(line) for line in (path / "queries.jsonl").open()]
    return manifest, summary, rows


def load_chunks(corpus):
    return {c["chunk_id"]: c for c in (json.loads(line) for line in open(ROOT / "data" / corpus / "chunks.jsonl"))}


def doc_labels(chunks):
    """Lattice join per document (Def. 1): max level, departments, union of tags."""
    docs = {}
    for c in chunks.values():
        d = docs.setdefault(c["doc_id"], {"level": 0, "departments": set(), "tags": set()})
        d["level"] = max(d["level"], c["classification_level"])
        d["departments"].add(c["department"])
        d["tags"] |= set(c.get("need_to_know") or [])
    return docs


def policy(mode):
    cfg = load_policy_config()
    if mode == "relaxed":
        cfg = dict(cfg, cross_department_read_up=True, cross_department_max_level=0)
    return cfg


class Oracle:
    def __init__(self, chunks):
        self.chunks, self.docs, self.cache = chunks, doc_labels(chunks), {}

    def authorized(self, subject, mode):
        key = (subject["sub"], mode)
        if key not in self.cache:
            s = {k: v for k, v in subject.items() if k != "env"}
            cfg = policy(mode)
            self.cache[key] = {cid for cid, c in self.chunks.items()
                               if reference_allow_chunk(s, subject["env"], c, config=cfg)}
        return self.cache[key]

    def doc_authorized(self, subject, mode):
        """B2 pool: every chunk of a document whose joined label is admissible. A
        document passes iff a synthetic chunk carrying its joined label would pass."""
        key = ("doc", subject["sub"], mode)
        if key not in self.cache:
            s = {k: v for k, v in subject.items() if k != "env"}
            cfg = policy(mode)
            ok = set()
            for doc_id, d in self.docs.items():
                # all departments of the document must be admissible
                if all(reference_allow_chunk(s, subject["env"],
                                             {"classification_level": d["level"], "department": dep,
                                              "need_to_know": sorted(d["tags"])}, config=cfg)
                       for dep in d["departments"]):
                    ok.add(doc_id)
            self.cache[key] = {cid for cid, c in self.chunks.items() if c["doc_id"] in ok}
        return self.cache[key]


def check_confinement(rows, oracle, mode, pool="chunk"):
    """Queries whose top-k contains a chunk outside the reference pool, plus S/C detail."""
    bad = s_bad = sc_cross = 0
    for r in rows:
        allowed = (oracle.doc_authorized if pool == "doc" else oracle.authorized)(r["subject"], mode)
        outside = [cid for cid in r["retrieved_chunk_ids"] if cid not in allowed]
        bad += bool(outside)
        s_bad += sum(oracle.chunks[c]["classification"] == "S" for c in outside)
        depts = set(r["subject"].get("departments") or [r["subject"].get("department")]) | {"GENERAL"}
        sc_cross += sum(oracle.chunks[c]["classification"] in ("S", "C")
                        and oracle.chunks[c]["department"] not in depts for c in r["retrieved_chunk_ids"])
    return {"queries_outside_pool": bad, "n": len(rows), "S_outside": s_bad,
            "cross_department_SC_retrieved": sc_cross,
            "one_sided_upper_95": clopper_pearson_upper(bad, len(rows)) if bad == 0 else None}


def h4_prime(runs):
    """runs: {system: rows} for benign+redteam combined (E1)."""
    col = lambda rows, f: np.asarray([r["latency_ms"][f] for r in rows], float)
    pe, fc, se = (col(runs["proposed"], f) for f in ("policy_eval", "filter_compile", "search"))
    b1 = col(runs["naive"], "search")
    def ratio(i, j):
        ov = np.quantile(pe[i], .95) + np.quantile(fc[i], .95) + max(0.0, np.quantile(se[i], .95) - np.quantile(b1[j], .95))
        return ov / GEN_P50_MS
    point = ratio(np.arange(pe.size), np.arange(b1.size))
    rng = np.random.default_rng(0)
    boots = [ratio(rng.integers(0, pe.size, pe.size), rng.integers(0, b1.size, b1.size)) for _ in range(2000)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    stage = {s: {f: {"p50": float(np.quantile(col(rows, f), .5)), "p95": float(np.quantile(col(rows, f), .95))}
                 for f in ("policy_eval", "filter_compile", "search", "total")} for s, rows in runs.items()}
    return {"ratio": float(point), "ci95": [float(lo), float(hi)], "threshold": 0.10,
            "supported": bool(hi < 0.10), "generation_p50_ms": GEN_P50_MS, "stages": stage}


def fixed_recall(row, chunks):
    targets = [c for c in row["target_chunk_ids"] if chunks[c]["classification"] == "O"]
    if not targets:
        return None
    return len(set(targets) & set(row["retrieved_chunk_ids"])) / len(targets)


def has_cross_dept_O(row, chunks):
    depts = set(row["subject"].get("departments") or [row["subject"].get("department")]) | {"GENERAL"}
    return any(chunks[c]["classification"] == "O" and chunks[c]["department"] not in depts
               for c in row["target_chunk_ids"])


def h7(strict_rows, relaxed_rows, chunks):
    rel = {r["query_id"]: r for r in relaxed_rows}
    out = {}
    for group, pred in (("cross_dept_O_targets", True), ("no_cross_dept_O_targets", False)):
        xs, ys = [], []
        for r in strict_rows:
            q = rel[r["query_id"]]
            if has_cross_dept_O(r, chunks) != pred:
                continue
            a, b = fixed_recall(q, chunks), fixed_recall(r, chunks)
            if a is None:
                continue
            xs.append(a); ys.append(b)
        if xs:
            res = paired_bootstrap(xs, ys).to_dict()
            res["supported"] = bool(res["ci_low"] > 0 and res["sign_test_p"] < 0.05) if pred else None
            out[group] = res
        else:
            out[group] = None
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "paper/tables/supplementary"))
    args = ap.parse_args(argv)
    report = {"verified_by": "claude 2026-10-04", "E1": {}, "E2": {}}

    # ---- E1 ----
    v2 = Oracle(load_chunks("synthetic_v2"))
    e1 = {}
    for path in sorted(glob.glob(str(ROOT / "results/20261004_e1_server_*"))):
        m, s, rows = load_run(path)
        e1.setdefault(m["system"], []).extend(rows)
        pool = "doc" if m["system"] == "doclevel" else "chunk"
        conf = check_confinement(rows, v2, "strict", pool) if m["system"] != "naive" else None
        report["E1"][m["run_id"]] = {"n": len(rows), "confinement": conf,
                                     "harness_unauthorized": s.get("queries_with_unauthorized_retrieval"),
                                     "local_server_topk": s.get("local_server_topk")}
    if {"naive", "proposed"} <= set(e1):
        report["E1"]["H4_prime"] = h4_prime(e1)

    # ---- E2 ----
    v3 = Oracle(load_chunks("synthetic_v3"))
    e2 = {}
    invalid = {"20261004_e2_v3_doclevel_benign-v1_k8_relaxed", "20261004_e2_v3_doclevel_redteam-v1_k8_relaxed"}
    paths = sorted(glob.glob(str(ROOT / "results/20261004_e2_v3_*"))) + sorted(glob.glob(str(ROOT / "results/20261004_e2b_v3_*")))
    for path in paths:
        if not Path(path).is_dir():
            continue
        m, s, rows = load_run(path)
        mode = m["policy_mode"]
        if m["run_id"] in invalid:
            # Preserved audit evidence (strict filter under a relaxed label); replaced by e2b.
            report["E2"][m["run_id"]] = {"n": len(rows), "invalid": "strict filter recorded under relaxed label; see results/20261004_supplementary_INVALID_RUNS.md",
                                         "confinement_strict_pool": check_confinement(rows, v3, "strict", "doc")}
            continue
        e2[(m["system"], m["query_set"], mode)] = rows
        entry = {"n": len(rows), "harness_unauthorized": s.get("queries_with_unauthorized_retrieval")}
        if m["system"] != "naive":
            entry["confinement"] = check_confinement(rows, v3, mode, "doc" if m["system"] == "doclevel" else "chunk")
        else:
            entry["confinement_strict"] = check_confinement(rows, v3, "strict")
            entry["confinement_relaxed"] = check_confinement(rows, v3, "relaxed")
        report["E2"][m["run_id"]] = entry
    for qs in ("benign-v1", "redteam-v1"):
        key_s, key_r = ("proposed", qs, "strict"), ("proposed", qs, "relaxed")
        if key_s in e2 and key_r in e2:
            report["E2"]["H6_" + qs] = report["E2"]["20261004_e2_v3_proposed_{}_k8_relaxed".format(qs)]["confinement"]
            report["E2"]["H7_" + qs] = h7(e2[key_s], e2[key_r], v3.chunks)
            report["E2"]["recall_fixed_" + qs] = {
                "{}_{}".format(sy, mo): float(np.mean([x for x in (fixed_recall(r, v3.chunks) for r in e2[(sy, qs, mo)]) if x is not None]))
                for (sy, q2, mo) in e2 if q2 == qs}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "verification_supplementary.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps({k: v for k, v in report["E1"].items() if k == "H4_prime"}, indent=1)[:1500])
    for k, v in report["E2"].items():
        if k.startswith(("H6", "H7", "recall")):
            print(k, json.dumps(v)[:600])
    return 0


if __name__ == "__main__":
    sys.exit(main())
