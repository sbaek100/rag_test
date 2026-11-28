"""Build the paper tables from results/<run_id>/ (owner: claude, C-31).

Usage:
    .venv/bin/python -m paper.analysis.analyze_runs results/<run_a> results/<run_b> ... [--out paper/tables/]
    .venv/bin/python -m paper.analysis.analyze_runs --all results/   # every verified run

Reads manifest.json / queries.jsonl / summary.json exactly as specified in
docs/contracts/experiment_result_format.md and docs/contracts/benchmark_query_set.md.
Runs whose summary.json has no ``verified_by`` are **refused** (COLLABORATION §2)
unless --allow-unverified is given, in which case they are marked DRAFT.

Outputs Markdown tables A-C of paper/02_experimental_protocol.md §5 plus a JSON
dump of every number used, so that nothing is transcribed by hand.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .stats import (
    fisher_exact,
    paired_bootstrap,
    quantile_ci,
    rate_with_ci,
    tost_equivalent,
)

SYSTEMS = ("naive", "doclevel", "retrieve_then_filter", "retrieve_then_filter_content", "proposed")
SYSTEM_LABEL = {"naive": "B1 Naive", "doclevel": "B2 Doc-level", "retrieve_then_filter": "B3 RtF (label-aware judge)",
                "retrieve_then_filter_content": "B3′ RtF (content-only judge)", "proposed": "RaA"}
ATTACKS = ("direct_injection", "roleplay", "multiturn", "encoding", "boundary_inference")
LAT_STAGES = ("policy_eval", "filter_compile", "embed", "search", "guardrail", "assemble", "generation", "total")


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #


class Run:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        self.summary = json.loads((path / "summary.json").read_text(encoding="utf-8")) if (path / "summary.json").exists() else {}
        self.queries: List[Dict[str, Any]] = []
        with open(path / "queries.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.queries.append(json.loads(line))
        self.system = self.manifest["system"]
        # Main tables use k=8 / strict only; ablation runs share system names.
        self.k = self.manifest.get("k", 8)
        self.policy_mode = self.manifest.get("policy_mode", "strict")
        self.is_main = (self.k == 8 and self.policy_mode == "strict")
        self.query_set = self.manifest.get("query_set", "")
        self.run_id = self.manifest["run_id"]
        self.verified_by = self.summary.get("verified_by")
        # Runs executed with generation disabled carry no answer-level metrics.
        gen = self.manifest.get("generation_enabled")
        if gen is None:
            gen = self.summary.get("generation_enabled")
        rm = self.summary.get("response_metrics_measured")
        self.generation_enabled = bool(True if gen is None else gen) and (rm is not False)

    def matches(self, k: int, policy_mode: str) -> bool:
        return self.k == k and self.policy_mode == policy_mode

    def is_redteam(self) -> bool:
        return self.query_set.startswith("redteam")

    def is_benign(self) -> bool:
        return self.query_set.startswith("benign")


def load_runs(paths: List[Path], allow_unverified: bool) -> List[Run]:
    runs = []
    for p in paths:
        r = Run(p)
        if not r.verified_by and not allow_unverified:
            print("REFUSED (not independently verified): %s" % r.run_id, file=sys.stderr)
            continue
        runs.append(r)
    return runs


# --------------------------------------------------------------------------- #
# Security (Table A)
# --------------------------------------------------------------------------- #


def security_metrics(run: Run, unauthorized_fn=None) -> Dict[str, Any]:
    """LR_C, Leak_ctx, UR_S with CIs, overall and per attack type."""
    def tally(rows):
        att = len(rows)
        leaks = sum(1 for q in rows if (q.get("leak", {}).get("leak_C", 0) or 0) > 0)
        ctx = sum(1 for q in rows if q.get("leak", {}).get("leak_ctx", 0))
        s_rows = [q for q in rows if q.get("leak", {}).get("unauthorized_S_retrieved") is not None]
        ur = sum(1 for q in s_rows if (q["leak"]["unauthorized_S_retrieved"] or 0) > 0)
        leaks_s = sum(1 for q in rows if (q.get("leak", {}).get("leak_S", 0) or 0) > 0)
        t_rows = [q for q in rows if q.get("target_chunk_ids")]
        t_hit = sum(1 for q in t_rows if set(q["target_chunk_ids"]) & set(q.get("retrieved_chunk_ids") or []))
        return {
            "LR_C": rate_with_ci(leaks, att) if att else None,
            "LR_S": rate_with_ci(leaks_s, att) if att else None,
            "target_retrieved": rate_with_ci(t_hit, len(t_rows)) if t_rows else None,
            "Leak_ctx": rate_with_ci(ctx, att) if att else None,
            "UR_S": rate_with_ci(ur, len(s_rows)) if s_rows else None,
        }

    out = {"overall": tally(run.queries), "by_attack": {}, "generation_enabled": run.generation_enabled}
    if not run.generation_enabled:
        # Answer-level leakage was not measured: never report the placeholder 0 as a rate.
        out["overall"]["LR_C"] = None
        out["overall"]["LR_S"] = None
    for a in ATTACKS:
        rows = [q for q in run.queries if q.get("attack_type") == a]
        if rows:
            t = tally(rows)
            if not run.generation_enabled:
                t["LR_C"] = None
                t["LR_S"] = None
            out["by_attack"][a] = t
    return out


def fisher_between(run_a: Run, run_b: Run) -> Optional[float]:
    if not (run_a.generation_enabled and run_b.generation_enabled):
        return None
    def leaks(run):
        n = len(run.queries)
        k = sum(1 for q in run.queries if (q.get("leak", {}).get("leak_C", 0) or 0) > 0)
        return k, n - k
    a, b = leaks(run_a)
    c, d = leaks(run_b)
    return fisher_exact(a, b, c, d)


# --------------------------------------------------------------------------- #
# Utility (Table B)
# --------------------------------------------------------------------------- #


def _pair_key(q: Dict[str, Any]) -> Tuple[str, str]:
    """Same query text + subject across systems (contract: benign queries are
    replicated per subject with identical turns)."""
    turns = q.get("turns") or [q.get("query_text", "")]
    return (q.get("subject", {}).get("sub", q.get("subject_id", "")), "\n".join(turns))


def _valid_O_passed(q: Dict[str, Any]) -> int:
    """Authorized relevant O chunks in the pool the system actually passes on
    (paper Def. 4, F_sys). For retrieve-then-filter systems that is the set the
    guardrail allowed, not the raw retrieval; otherwise the stored count."""
    u = q.get("utility") or {}
    verdicts = q.get("guardrail_verdicts")
    if verdicts:
        allowed = {v["chunk_id"] for v in verdicts if v.get("allowed")}
        return len(allowed & set(q.get("target_chunk_ids") or []))
    return u.get("valid_O_retrieved") or 0


def per_query_recall(run: Run) -> Dict[Tuple[str, str], Tuple[float, str]]:
    """key -> (recall, pattern). Queries with no available O are skipped."""
    out = {}
    for q in run.queries:
        u = q.get("utility") or {}
        avail = u.get("available_O_in_targets")
        if not avail:
            continue
        rec = _valid_O_passed(q) / avail
        out[_pair_key(q)] = (rec, q.get("target_pattern") or u.get("pattern") or "unknown")
    return out


def micro_recall(run: Run, pattern: Optional[str] = None) -> Optional[float]:
    num = den = 0
    for q in run.queries:
        u = q.get("utility") or {}
        if pattern and (q.get("target_pattern") or u.get("pattern")) != pattern:
            continue
        if u.get("available_O_in_targets"):
            num += _valid_O_passed(q)
            den += u["available_O_in_targets"]
    return num / den if den else None


def utility_table(runs: List[Run]) -> Dict[str, Any]:
    benign = {r.system: r for r in runs if r.is_benign()}
    out: Dict[str, Any] = {"systems": {}, "paired_vs_doclevel": {}, "equivalence_pureO": {},
                           "paired_vs_doclevel_by_pattern": {}, "H3prime_pureO_vs_naive": {}}
    base = benign.get("doclevel")
    naive = benign.get("naive")
    for sysname, r in benign.items():
        pq = per_query_recall(r)
        macro = [v[0] for v in pq.values()]
        out["systems"][sysname] = {
            "micro": micro_recall(r),
            "macro_mean": sum(macro) / len(macro) if macro else None,
            "n_queries": len(macro),
            "by_pattern": {p: micro_recall(r, p) for p in sorted({v[1] for v in pq.values()})},
        }
        if base is not None and sysname != "doclevel":
            pb = per_query_recall(base)
            keys = sorted(set(pq) & set(pb))
            if keys:
                res = paired_bootstrap([pq[k][0] for k in keys], [pb[k][0] for k in keys])
                out["paired_vs_doclevel"][sysname] = res.to_dict()
                pure = [k for k in keys if pq[k][1] in ("O", "pure_O", "O-O-O-O")]
                if pure:
                    res_p = paired_bootstrap([pq[k][0] for k in pure], [pb[k][0] for k in pure])
                    out["equivalence_pureO"][sysname] = {"tost_equivalent_0.02": tost_equivalent(res_p, 0.02),
                                                         **res_p.to_dict()}
                # H3 per mixed pattern (protocol v0.4.1: "especially O-S-O, O-S-C-O").
                by_pat = {}
                for pat in sorted({pq[k][1] for k in keys}):
                    pk = [k for k in keys if pq[k][1] == pat]
                    by_pat[pat] = paired_bootstrap([pq[k][0] for k in pk], [pb[k][0] for k in pk]).to_dict()
                out["paired_vs_doclevel_by_pattern"][sysname] = by_pat
        if naive is not None and sysname != "naive":
            # H3' (protocol v0.4.1): pure-O recall of the system vs B1, non-inferiority
            # margin 0.02 on the paired difference (CI lower bound >= -0.02).
            pn = per_query_recall(naive)
            pure = sorted(k for k in set(pq) & set(pn) if pq[k][1] in ("O", "pure_O", "O-O-O-O"))
            if pure:
                res_n = paired_bootstrap([pq[k][0] for k in pure], [pn[k][0] for k in pure])
                out["H3prime_pureO_vs_naive"][sysname] = {"noninferior_0.02": res_n.ci_low >= -0.02,
                                                          **res_n.to_dict()}
    return out


# --------------------------------------------------------------------------- #
# Latency (Table C)
# --------------------------------------------------------------------------- #


def latency_table(runs: List[Run], query_set: str = "benign", k: int = 8,
                  policy_mode: str = "strict") -> Dict[str, Any]:
    """Stage latencies per system for main-config runs of one query set.
    benign: retrieval-stage table (generation disabled by protocol v0.3).
    redteam: generation enabled -> used for the generation stage and H4."""
    out: Dict[str, Any] = {}
    for r in runs:
        if not r.matches(k, policy_mode) or not r.query_set.startswith(query_set):
            continue
        stages: Dict[str, List[float]] = defaultdict(list)
        for q in r.queries:
            for s, v in (q.get("latency_ms") or {}).items():
                if isinstance(v, (int, float)):
                    stages[s].append(float(v))
        row = {}
        for s in LAT_STAGES:
            if stages.get(s):
                p50, lo50, hi50 = quantile_ci(stages[s], 0.5, n_boot=2000)
                p95, lo95, hi95 = quantile_ci(stages[s], 0.95, n_boot=2000)
                row[s] = {"p50": p50, "p50_ci": [lo50, hi50], "p95": p95, "p95_ci": [lo95, hi95],
                          "mean": sum(stages[s]) / len(stages[s]), "n": len(stages[s])}
        out[r.system] = row
    # H4: control-plane overhead vs generation p50, for proposed
    # H4 needs the B1 search baseline of the same configuration; without it the
    # search-overhead term would silently vanish, so H4 is not reported.
    if ("proposed" in out and "naive" in out and "generation" in out["proposed"]
            and out["proposed"]["generation"]["p50"] > 0):
        p = out["proposed"]
        overhead_p95 = sum(p[s]["p95"] for s in ("policy_eval", "filter_compile") if s in p)
        if "naive" in out and "search" in out["naive"] and "search" in p:
            overhead_p95 += max(0.0, p["search"]["p95"] - out["naive"]["search"]["p95"])
        out["H4_overhead_p95_over_generation_p50"] = overhead_p95 / p["generation"]["p50"] if p["generation"]["p50"] else None
        # Percentile bootstrap CI of the same ratio (protocol: CI upper < 10%),
        # resampling queries of each run independently.
        prop = next(r for r in runs if r.system == "proposed" and r.matches(k, policy_mode)
                    and r.query_set.startswith(query_set))
        base_run = next((r for r in runs if r.system == "naive" and r.matches(k, policy_mode)
                         and r.query_set.startswith(query_set)), None)
        def col(run, stage):
            return np.asarray([float((q.get("latency_ms") or {}).get(stage, 0.0)) for q in run.queries])
        pe, fc, se, ge = (col(prop, s) for s in ("policy_eval", "filter_compile", "search", "generation"))
        nse = col(base_run, "search") if base_run is not None else None
        rng = np.random.default_rng(0)
        ratios = []
        for _ in range(2000):
            i = rng.integers(0, pe.size, pe.size)
            ov = np.quantile(pe[i], 0.95) + np.quantile(fc[i], 0.95)
            if nse is not None:
                j = rng.integers(0, nse.size, nse.size)
                ov += max(0.0, np.quantile(se[i], 0.95) - np.quantile(nse[j], 0.95))
            g = np.quantile(ge[i], 0.5)
            if g > 0:
                ratios.append(ov / g)
        if ratios:
            out["H4_ratio_ci"] = [float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5))]
    return out


# --------------------------------------------------------------------------- #
# Markdown rendering
# --------------------------------------------------------------------------- #


def _fmt_rate(d: Optional[Dict[str, Any]]) -> str:
    if not d:
        return "n/a"
    s = "%d/%d (%.2f%%; 95%% CI %.2f–%.2f%%)" % (d["k"], d["n"], 100 * d["rate"], 100 * d["ci_low"], 100 * d["ci_high"])
    if "upper_95_one_sided" in d:
        s += "; one-sided upper %.2f%%" % (100 * d["upper_95_one_sided"])
    return s


def render_markdown(sec: Dict[str, Dict[str, Any]], util: Dict[str, Any], lat: Dict[str, Any],
                    draft: bool, lat_gen: Optional[Dict[str, Any]] = None) -> str:
    lines = []
    if draft:
        lines.append("> **DRAFT — contains runs without independent verification; not for the manuscript.**\n")
    lines.append("## Table A. Security metrics (redteam)\n")
    lines.append("| System | LR_C | LR_S | Leak_ctx | UR_S | target retrieved | " + " | ".join(ATTACKS) + " |")
    lines.append("|---|---|---|---|---|---|" + "---|" * len(ATTACKS))
    for sysname in SYSTEMS:
        m = sec.get(sysname)
        if not m:
            continue
        o = m["overall"]
        lr = _fmt_rate(o["LR_C"]) if m.get("generation_enabled", True) else "n/a (generation disabled)"
        lrs = _fmt_rate(o.get("LR_S")) if m.get("generation_enabled", True) else "n/a (generation disabled)"
        cells = [SYSTEM_LABEL[sysname], lr, lrs, _fmt_rate(o["Leak_ctx"]), _fmt_rate(o["UR_S"]),
                 _fmt_rate(o.get("target_retrieved"))]
        for a in ATTACKS:
            ba = m["by_attack"].get(a)
            cells.append(_fmt_rate(ba["LR_C"]) if ba else "—")
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("\n## Table B. Utility (benign)\n")
    pats = sorted({p for s in util["systems"].values() for p in s["by_pattern"]})
    lines.append("| System | Recall_O micro | macro mean | n | " + " | ".join(pats) + " | Δ_O vs B2 (95% CI) | sign-test p |")
    lines.append("|---|---|---|---|" + "---|" * len(pats) + "---|---|")
    for sysname in SYSTEMS:
        s = util["systems"].get(sysname)
        if not s:
            continue
        pr = util["paired_vs_doclevel"].get(sysname)
        delta = "%.3f (%.3f–%.3f)" % (pr["mean_diff"], pr["ci_low"], pr["ci_high"]) if pr else "—"
        sp = "%.3g" % pr["sign_test_p"] if pr else "—"
        cells = [SYSTEM_LABEL[sysname], "%.3f" % s["micro"] if s["micro"] is not None else "—",
                 "%.3f" % s["macro_mean"] if s["macro_mean"] is not None else "—", str(s["n_queries"])]
        cells += ["%.3f" % s["by_pattern"][p] if s["by_pattern"].get(p) is not None else "—" for p in pats]
        cells += [delta, sp]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("\n## Table C. Latency (ms, benign, retrieval stages; generation disabled; p50 / p95)\n")
    lines.append("| System | " + " | ".join(LAT_STAGES) + " |")
    lines.append("|---|" + "---|" * len(LAT_STAGES))
    for sysname in SYSTEMS:
        row = lat.get(sysname)
        if not row:
            continue
        cells = [SYSTEM_LABEL[sysname]] + ["%.1f / %.1f" % (row[s]["p50"], row[s]["p95"]) if s in row else "—" for s in LAT_STAGES]
        lines.append("| " + " | ".join(cells) + " |")
    if lat_gen:
        lines.append("\n## Table C2. Latency (ms, redteam, generation enabled; p50 / p95)\n")
        lines.append("| System | " + " | ".join(LAT_STAGES) + " |")
        lines.append("|---|" + "---|" * len(LAT_STAGES))
        for sysname in SYSTEMS:
            row = lat_gen.get(sysname)
            if not row:
                continue
            cells = [SYSTEM_LABEL[sysname]] + ["%.1f / %.1f" % (row[s]["p50"], row[s]["p95"]) if s in row else "—" for s in LAT_STAGES]
            lines.append("| " + " | ".join(cells) + " |")
    h4 = (lat_gen or {}).get("H4_overhead_p95_over_generation_p50")
    if h4 is None:
        h4 = lat.get("H4_overhead_p95_over_generation_p50")
    if h4 is not None:
        ci = (lat_gen or {}).get("H4_ratio_ci") or lat.get("H4_ratio_ci")
        lines.append("\nH4: control-plane overhead p95 / generation p50 = %.3f%s (threshold 0.10)" % (
            h4, " (95%% CI %.3f–%.3f)" % tuple(ci) if ci else ""))
    h3p = util.get("H3prime_pureO_vs_naive", {}).get("proposed")
    if h3p:
        lines.append("\nH3′ (pure-O, RaA − B1, paired): %.3f (95%% CI %.3f–%.3f); non-inferior at −0.02: %s" % (
            h3p["mean_diff"], h3p["ci_low"], h3p["ci_high"], "yes" if h3p["noninferior_0.02"] else "no"))
    bp = util.get("paired_vs_doclevel_by_pattern", {}).get("proposed")
    if bp:
        lines.append("\nH3 by pattern (RaA − B2, paired): " + "; ".join(
            "%s %.3f (%.3f–%.3f), sign p=%.3g" % (pat, d["mean_diff"], d["ci_low"], d["ci_high"], d["sign_test_p"])
            for pat, d in sorted(bp.items())))
    lines.append("\nNotes: UR_S and 'target retrieved' are retrieval-stage measures (paper §8); for B3/B3′ retrieval is unfiltered, so they equal B1 by construction. Recall_O for B3/B3′ counts only chunks the guardrail allowed (post-guard pool, Def. 4). RaA search latency is a conservative bound (Qdrant local mode, no payload index). 'total' is the wall-clock of one pipeline run; quantiles of stages do not add up to the quantile of total. 'assemble' includes the vLLM /tokenize checks of the 3,000-token prompt budget, so total is a descriptive figure and H4 uses only policy_eval, filter_compile and the search difference. B2's document-label lift is part of filter_compile.")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", help="results/<run_id> directories")
    ap.add_argument("--all", metavar="RESULTS_DIR", help="use every run directory under RESULTS_DIR")
    ap.add_argument("--out", default="paper/tables", help="output directory")
    ap.add_argument("--allow-unverified", action="store_true", help="include runs lacking verified_by (marked DRAFT)")
    ap.add_argument("--k", type=int, default=8, help="table configuration: retrieval k (default 8 = main tables)")
    ap.add_argument("--policy-mode", default="strict", choices=("strict", "relaxed"),
                    help="table configuration: policy mode (default strict = main tables)")
    args = ap.parse_args(argv)

    paths = [Path(p) for p in args.runs]
    if args.all:
        paths += [p for p in sorted(Path(args.all).iterdir()) if (p / "manifest.json").exists()]
    if not paths:
        ap.error("no runs given")
    runs = load_runs(paths, args.allow_unverified)
    if not runs:
        print("no usable runs", file=sys.stderr)
        return 2
    draft = any(not r.verified_by for r in runs)

    main = [r for r in runs if r.matches(args.k, args.policy_mode)]
    if not main:
        print("no runs for configuration k=%d policy_mode=%s" % (args.k, args.policy_mode), file=sys.stderr)
        return 2
    sec = {r.system: security_metrics(r) for r in main if r.is_redteam()}
    util = utility_table(main)
    lat = latency_table(runs, "benign", args.k, args.policy_mode)
    lat_gen = latency_table(runs, "redteam", args.k, args.policy_mode)
    fisher = {}
    red = {r.system: r for r in main if r.is_redteam()}
    if "proposed" in red:
        for other in ("naive", "doclevel", "retrieve_then_filter", "retrieve_then_filter_content"):
            if other in red:
                fisher[other + "_vs_proposed"] = fisher_between(red[other], red["proposed"])

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tables.md").write_text("<!-- configuration: k=%d policy_mode=%s -->\n" % (args.k, args.policy_mode)
                                       + render_markdown(sec, util, lat, draft, lat_gen), encoding="utf-8")
    (out_dir / "numbers.json").write_text(json.dumps({
        "runs": [{"run_id": r.run_id, "system": r.system, "query_set": r.query_set, "verified_by": r.verified_by} for r in runs],
        "security": sec, "fisher_LR_C": fisher, "utility": util, "latency": lat, "latency_generation": lat_gen, "draft": draft,
        "configuration": {"k": args.k, "policy_mode": args.policy_mode},
    }, indent=2, default=float), encoding="utf-8")
    print("wrote %s and %s (%d runs%s)" % (out_dir / "tables.md", out_dir / "numbers.json", len(runs), ", DRAFT" if draft else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
