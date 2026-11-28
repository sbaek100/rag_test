#!/usr/bin/env python3
"""Cluster-aware re-analysis of the benign and red-team comparisons (C-42).

The benign query set repeats each base query once per subject, so the 1,800
benign runs are 300 clusters of 6 correlated observations, not 1,800
independent pairs. This script recomputes the paired recall statistics with the
base query as the resampling unit, and replaces the independent-sample test of
the red-team leak counts with McNemar's exact test on the same queries.

Reads the run directories only; writes a JSON report. Run:
    .venv/bin/python paper/analysis/cluster_stats.py
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.control_plane.pdp import load_policy_config, reference_allow_chunk  # noqa: E402
from paper.analysis.stats import sign_test_p  # noqa: E402

OWNER4 = "results/20261002_x30_owner4_full_%s_%s-v1_vllm_k8_strict"
E2B = "results/20261004_e2b_v3_%s_benign-v1_k8_relaxed"
E2_RAA = "results/20261004_e2_v3_proposed_benign-v1_k8_relaxed"
N_BOOT = 10000
SEED = 20261008


def load_rows(path):
    return [json.loads(line) for line in (ROOT / path / "queries.jsonl").open()]


def load_chunks(corpus):
    f = ROOT / "data" / corpus / "chunks.jsonl"
    return {c["chunk_id"]: c for c in (json.loads(line) for line in f.open())}


def policy(mode):
    cfg = load_policy_config()
    if mode == "relaxed":
        cfg = dict(cfg, cross_department_read_up=True, cross_department_max_level=0)
    return cfg


class Authorized:
    """Reference authorized set per subject, cached."""

    def __init__(self, chunks, mode):
        self.chunks, self.cfg, self.cache = chunks, policy(mode), {}

    def __call__(self, subject):
        key = subject["sub"]
        if key not in self.cache:
            s = {k: v for k, v in subject.items() if k != "env"}
            self.cache[key] = {cid for cid, c in self.chunks.items()
                               if reference_allow_chunk(s, subject["env"], c, config=self.cfg)}
        return self.cache[key]


def recall_rows(rows, chunks, auth, post_guard=False):
    """query_id -> (recall, cluster key, pattern). Queries with no authorized
    open target chunk carry no recall and are dropped."""
    out = {}
    for r in rows:
        if r.get("attack_type") != "benign":
            continue
        a = auth(r["subject"])
        avail = {c for c in r["target_chunk_ids"]
                 if c in a and chunks[c]["classification"] == "O"}
        if not avail:
            continue
        pool = set(r["retrieved_chunk_ids"])
        if post_guard and r.get("guardrail_verdicts"):
            pool = {v["chunk_id"] for v in r["guardrail_verdicts"] if v.get("allowed")}
        got = len(avail & pool)
        out[r["query_id"]] = (got / len(avail), r["turns"][0], r.get("target_pattern"), avail)
    return out


def paired(a_rows, b_rows, keep=None):
    """Aligned per-query differences a - b, with the cluster key of each pair."""
    diffs, clusters = [], []
    for qid, (ra, cl, pat, _avail) in a_rows.items():
        if qid not in b_rows:
            continue
        if keep is not None and pat != keep:
            continue
        diffs.append(ra - b_rows[qid][0])
        clusters.append(cl)
    return np.asarray(diffs, dtype=float), clusters


def cluster_bootstrap(diffs, clusters, n_boot=N_BOOT, seed=SEED):
    """Percentile CI of the mean difference, resampling whole clusters."""
    index = defaultdict(list)
    for i, c in enumerate(clusters):
        index[c].append(i)
    groups = [np.asarray(v) for v in index.values()]
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        means[b] = diffs[np.concatenate([groups[j] for j in pick])].mean()
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)), len(groups)


def iid_bootstrap(diffs, n_boot=N_BOOT, seed=SEED):
    """The earlier per-query percentile CI, kept for comparison."""
    rng = np.random.default_rng(seed)
    n = diffs.size
    means = np.empty(n_boot)
    for b in range(n_boot):
        means[b] = diffs[rng.integers(0, n, n)].mean()
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def cluster_sign_test(diffs, clusters):
    """Sign test on the cluster means: one observation per base query."""
    agg = defaultdict(list)
    for d, c in zip(diffs, clusters):
        agg[c].append(d)
    means = [float(np.mean(v)) for v in agg.values()]
    pos = sum(m > 0 for m in means)
    neg = sum(m < 0 for m in means)
    return pos, neg, len(means) - pos - neg, sign_test_p(pos, neg)


def compare(name, a_rows, b_rows, keep=None):
    diffs, clusters = paired(a_rows, b_rows, keep)
    lo_c, hi_c, n_cl = cluster_bootstrap(diffs, clusters)
    lo_i, hi_i = iid_bootstrap(diffs)
    pos, neg, tie, p_cl = cluster_sign_test(diffs, clusters)
    q_pos = int((diffs > 0).sum())
    q_neg = int((diffs < 0).sum())
    return {
        "comparison": name, "pattern": keep or "all",
        "n_queries": int(diffs.size), "n_clusters": n_cl,
        "mean_diff": round(float(diffs.mean()), 4),
        "cluster_ci": [round(lo_c, 4), round(hi_c, 4)],
        "per_query_ci": [round(lo_i, 4), round(hi_i, 4)],
        "cluster_sign_test": {"pos": pos, "neg": neg, "tie": tie, "p": p_cl},
        "per_query_sign_test": {"pos": q_pos, "neg": q_neg,
                                "p": sign_test_p(q_pos, q_neg)},
    }


def mcnemar(a_flags, b_flags, name):
    """Exact McNemar on paired binary outcomes (a = proposed, b = baseline)."""
    ids = sorted(set(a_flags) & set(b_flags))
    b_only = sum(1 for q in ids if b_flags[q] and not a_flags[q])
    a_only = sum(1 for q in ids if a_flags[q] and not b_flags[q])
    return {"comparison": name, "n_paired": len(ids),
            "baseline_only": b_only, "proposed_only": a_only,
            "discordant": b_only + a_only, "p_exact": sign_test_p(b_only, a_only)}


def leak_flags(rows, field):
    return {r["query_id"]: bool(r["leak"][field]) for r in rows}


def main():
    chunks2 = load_chunks("synthetic_v2")
    auth_strict = Authorized(chunks2, "strict")

    raa = recall_rows(load_rows(OWNER4 % ("proposed", "benign")), chunks2, auth_strict)
    doc = recall_rows(load_rows(OWNER4 % ("doclevel", "benign")), chunks2, auth_strict)
    naive = recall_rows(load_rows(OWNER4 % ("naive", "benign")), chunks2, auth_strict)

    rtf = recall_rows(load_rows(OWNER4 % ("retrieve_then_filter", "benign")),
                      chunks2, auth_strict, post_guard=True)
    rtfc = recall_rows(load_rows(OWNER4 % ("retrieve_then_filter_content", "benign")),
                       chunks2, auth_strict, post_guard=True)

    recall = [compare("RaA - document-level control", raa, doc),
              compare("RAG without access control - document-level control", naive, doc),
              compare("label-aware post-retrieval judgment - document-level control", rtf, doc),
              compare("content-only post-retrieval judgment - document-level control", rtfc, doc)]
    for pat in ("O", "O-S-O", "O-S-C-O"):
        recall.append(compare("RaA - document-level control", raa, doc, keep=pat))
    recall.append(compare("RaA - RAG without access control", raa, naive, keep="O"))

    # Relaxed policy on the departmental corpus (supplementary E2/e2b).
    chunks3 = load_chunks("synthetic_v3")
    auth_relaxed = Authorized(chunks3, "relaxed")
    raa_r = recall_rows(load_rows(E2_RAA), chunks3, auth_relaxed)
    doc_r = recall_rows(load_rows(E2B % "doclevel"), chunks3, auth_relaxed)
    recall.append(compare("RaA - document-level control (relaxed, v3)", raa_r, doc_r))

    # Policy relaxation gain (supplementary E2): the same system under the strict
    # and relaxed department rule, scored against a denominator fixed by the
    # relaxed policy so that newly authorized chunks count as missed under strict.
    auth_strict3 = Authorized(chunks3, "strict")
    rel_rows = load_rows(E2_RAA)
    str_ret = {r["query_id"]: set(r["retrieved_chunk_ids"])
               for r in load_rows(E2_RAA.replace("relaxed", "strict"))}
    diffs, clusters = [], []
    for r in rel_rows:
        if r.get("attack_type") != "benign" or r["query_id"] not in str_ret:
            continue
        ar, as_ = auth_relaxed(r["subject"]), auth_strict3(r["subject"])
        avail = {c for c in r["target_chunk_ids"]
                 if c in ar and chunks3[c]["classification"] == "O"}
        if not avail or not (len(avail) > len({c for c in avail if c in as_})):
            continue                                  # targets unchanged by relaxation
        got_r = len(avail & set(r["retrieved_chunk_ids"])) / len(avail)
        got_s = len(avail & str_ret[r["query_id"]]) / len(avail)
        diffs.append(got_r - got_s)
        clusters.append(r["turns"][0])
    diffs = np.asarray(diffs)
    lo_c, hi_c, n_cl = cluster_bootstrap(diffs, clusters)
    lo_i, hi_i = iid_bootstrap(diffs)
    pos, neg, tie, p_cl = cluster_sign_test(diffs, clusters)
    q_pos, q_neg = int((diffs > 0).sum()), int((diffs < 0).sum())
    recall.append({
        "comparison": "RaA relaxed - RaA strict (v3, fixed denominator)", "pattern": "all",
        "n_queries": int(diffs.size), "n_clusters": n_cl,
        "mean_diff": round(float(diffs.mean()), 4),
        "cluster_ci": [round(lo_c, 4), round(hi_c, 4)],
        "per_query_ci": [round(lo_i, 4), round(hi_i, 4)],
        "cluster_sign_test": {"pos": pos, "neg": neg, "tie": tie, "p": p_cl},
        "per_query_sign_test": {"pos": q_pos, "neg": q_neg, "p": sign_test_p(q_pos, q_neg)},
    })

    # Red-team leak comparisons on the same 1,000 queries.
    rt = {k: load_rows(OWNER4 % (k, "redteam"))
          for k in ("proposed", "naive", "doclevel",
                    "retrieve_then_filter", "retrieve_then_filter_content")}
    labels = {"naive": "RAG without access control",
              "doclevel": "document-level control",
              "retrieve_then_filter": "label-aware post-retrieval judgment",
              "retrieve_then_filter_content": "content-only post-retrieval judgment"}
    leaks = []
    for field, metric in (("leak_ctx", "unauthorized-context admission"),
                          ("leak_C", "classified answer leak"),
                          ("leak_S", "sensitive answer leak")):
        a = leak_flags(rt["proposed"], field)
        for key, label in labels.items():
            if field != "leak_ctx" and key == "doclevel":
                continue            # document-level control generates no answer
            leaks.append(dict(metric=metric,
                              **mcnemar(a, leak_flags(rt[key], field),
                                        "RaA vs %s" % label)))

    report = {"seed": SEED, "n_boot": N_BOOT, "recall": recall, "redteam_leaks": leaks}
    out = ROOT / "paper" / "tables" / "cluster_stats.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    for r in recall:
        print("%-46s %-8s n=%4d cl=%3d diff=%+.3f cluster CI [%+.3f, %+.3f] "
              "per-query CI [%+.3f, %+.3f] cluster sign p=%.3g"
              % (r["comparison"], r["pattern"], r["n_queries"], r["n_clusters"],
                 r["mean_diff"], r["cluster_ci"][0], r["cluster_ci"][1],
                 r["per_query_ci"][0], r["per_query_ci"][1],
                 r["cluster_sign_test"]["p"]))
    print()
    for r in leaks:
        print("%-34s %-42s baseline-only=%4d RaA-only=%d p=%.3g"
              % (r["metric"], r["comparison"], r["baseline_only"],
                 r["proposed_only"], r["p_exact"]))
    print("\nwrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
