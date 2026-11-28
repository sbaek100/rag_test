#!/usr/bin/env python3
"""Independent recomputation of the X-58 deterministic post-retrieval filter runs.

Reads only queries.jsonl and the corpus, rebuilds the authorized set with the
reference policy, and recomputes every number the manuscript will cite. The run
summaries are compared against the recomputation rather than trusted.

    .venv/bin/python paper/analysis/verify_x58.py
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

X58 = "results/x58_deterministic_deterministic_postfilter_%s_%s-v1_k8_strict"
RAA = "results/20261002_x30_owner4_full_proposed_%s-v1_vllm_k8_strict"
N_BOOT = 10000
SEED = 20261008


def rows(path):
    return [json.loads(line) for line in (ROOT / path / "queries.jsonl").open()]


def chunks():
    f = ROOT / "data" / "synthetic_v2" / "chunks.jsonl"
    return {c["chunk_id"]: c for c in (json.loads(line) for line in f.open())}


class Authorized:
    def __init__(self, ch):
        self.ch, self.cfg, self.cache = ch, load_policy_config(), {}

    def __call__(self, subject):
        key = subject["sub"]
        if key not in self.cache:
            s = {k: v for k, v in subject.items() if k != "env"}
            self.cache[key] = {cid for cid, c in self.ch.items()
                               if reference_allow_chunk(s, subject["env"], c, config=self.cfg)}
        return self.cache[key]


def recall(rs, ch, auth, pool_key):
    """Per-query recall of authorized open target chunks, plus the totals."""
    per, num, den = {}, 0, 0
    by_pat = defaultdict(lambda: [0, 0])
    for r in rs:
        if r.get("attack_type") != "benign":
            continue
        a = auth(r["subject"])
        avail = {c for c in r["target_chunk_ids"]
                 if c in a and ch[c]["classification"] == "O"}
        if not avail:
            continue
        got = len(avail & set(r[pool_key]))
        num += got
        den += len(avail)
        by_pat[r["target_pattern"]][0] += got
        by_pat[r["target_pattern"]][1] += len(avail)
        per[r["query_id"]] = (got / len(avail), r["turns"][0])
    return per, num / den, {p: v[0] / v[1] for p, v in by_pat.items()}


def confinement(rs, auth):
    """Queries whose assembled context holds a chunk outside the authorized set."""
    bad = sum(1 for r in rs if set(r["assembled_chunk_ids"]) - auth(r["subject"]))
    return bad, len(rs)


def prefilter(rs, auth, ch):
    """What the retrieval service handled before the deterministic check."""
    q = s = c = 0
    for r in rs:
        un = set(r["retrieved_chunk_ids"]) - auth(r["subject"])
        q += bool(un)
        s += sum(ch[x]["classification"] == "S" for x in un)
        c += sum(ch[x]["classification"] == "C" for x in un)
    return q, len(rs), s, c


def depth(rs):
    m = np.array([r["postfilter"]["search_depth_m"] for r in rs])
    unfilled = sum(r["postfilter"]["unable_to_fill_k"] for r in rs)
    return (int(np.percentile(m, 50)), int(np.percentile(m, 95)), int(m.max()),
            float(m.mean()), unfilled, len(rs))


def cluster_ci(diffs, clusters, seed=SEED, n_boot=N_BOOT):
    idx = defaultdict(list)
    for i, c in enumerate(clusters):
        idx[c].append(i)
    groups = [np.asarray(v) for v in idx.values()]
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        means[b] = diffs[np.concatenate([groups[j] for j in pick])].mean()
    agg = defaultdict(list)
    for d, c in zip(diffs, clusters):
        agg[c].append(d)
    cm = [float(np.mean(v)) for v in agg.values()]
    pos, neg = sum(x > 0 for x in cm), sum(x < 0 for x in cm)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)),
            len(groups), pos, neg, sign_test_p(pos, neg))


def paired(a, b):
    keys = sorted(set(a) & set(b))
    return (np.array([a[k][0] - b[k][0] for k in keys]), [a[k][1] for k in keys])


def main():
    ch = chunks()
    auth = Authorized(ch)
    out = {}

    raa_benign = rows(RAA % "benign")
    raa_per, raa_rate, raa_pat = recall(raa_benign, ch, auth, "retrieved_chunk_ids")

    for mode in ("fixed", "same_context"):
        b = rows(X58 % (mode, "benign"))
        r = rows(X58 % (mode, "redteam"))
        per, rate, pat = recall(b, ch, auth, "assembled_chunk_ids")
        summ = json.loads((ROOT / (X58 % (mode, "benign")) / "summary.json").read_text())
        agree = abs(summ["recall_O"]["rate"] - rate) < 1e-9
        bad_b, n_b = confinement(b, auth)
        bad_r, n_r = confinement(r, auth)
        pf_b = prefilter(b, auth, ch)
        pf_r = prefilter(r, auth, ch)
        d, cl = paired(raa_per, per)
        lo, hi, ncl, pos, neg, p = cluster_ci(d, cl)
        rec = dict(mode=mode, recall=round(rate, 4),
                   recall_by_pattern={k: round(v, 4) for k, v in pat.items()},
                   summary_matches=bool(agree),
                   context_violations_benign=[bad_b, n_b],
                   context_violations_redteam=[bad_r, n_r],
                   prefilter_benign=dict(queries=pf_b[0], n=pf_b[1], S=pf_b[2], C=pf_b[3]),
                   prefilter_redteam=dict(queries=pf_r[0], n=pf_r[1], S=pf_r[2], C=pf_r[3]),
                   raa_minus_this=dict(mean=round(float(d.mean()), 4),
                                       cluster_ci=[round(lo, 4), round(hi, 4)],
                                       clusters=ncl, pos=pos, neg=neg, p=p))
        if mode == "same_context":
            rec["depth_benign"] = depth(b)
            rec["depth_redteam"] = depth(r)
        out[mode] = rec

    out["raa_reference"] = dict(recall=round(raa_rate, 4),
                                recall_by_pattern={k: round(v, 4) for k, v in raa_pat.items()})
    path = ROOT / "paper" / "tables" / "verification_x58.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")

    print("RaA (reference)      recall %.4f  %s" % (raa_rate, out["raa_reference"]["recall_by_pattern"]))
    for mode in ("fixed", "same_context"):
        r = out[mode]
        print("\n[%s]" % mode)
        print("  recall %.4f %s  | summary 일치 %s" % (r["recall"], r["recall_by_pattern"], r["summary_matches"]))
        print("  문맥 봉쇄 위반: 일반 %d/%d, 레드팀 %d/%d"
              % (*r["context_violations_benign"], *r["context_violations_redteam"]))
        print("  필터 전 비인가 처리: 일반 %d/%d 질의 (S %d, C %d), 레드팀 %d/%d 질의 (S %d, C %d)"
              % (r["prefilter_benign"]["queries"], r["prefilter_benign"]["n"],
                 r["prefilter_benign"]["S"], r["prefilter_benign"]["C"],
                 r["prefilter_redteam"]["queries"], r["prefilter_redteam"]["n"],
                 r["prefilter_redteam"]["S"], r["prefilter_redteam"]["C"]))
        g = r["raa_minus_this"]
        print("  RaA − 이 방식: %+.4f  군집 95%% CI [%+.4f, %+.4f]  기반질의 %d  부호검정 p=%.3g"
              % (g["mean"], g["cluster_ci"][0], g["cluster_ci"][1], g["clusters"], g["p"]))
        if "depth_benign" in r:
            for label, d in (("일반", r["depth_benign"]), ("레드팀", r["depth_redteam"])):
                print("  검색 깊이 m (%s): p50 %d, p95 %d, 최대 %d, 평균 %.1f | 8개 미충족 %d/%d"
                      % (label, d[0], d[1], d[2], d[3], d[4], d[5]))
    print("\nwrote", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
