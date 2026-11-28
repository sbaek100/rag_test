#!/usr/bin/env python3
"""X-6x experiment B: per-request cost of four retrieval paths on one Qdrant server
(plans/x6x_supplementary_experiments.md §3).

Methods (all k = 8, strict policy, same server process, collection, HNSW ef and query vectors):
  naive          unfiltered top-8
  raa            OPA decision -> compiled filter -> filtered top-8
  post_fixed     OPA decision -> unfiltered top-8 -> in-process check of the same compiled constraints
  post_adaptive  as post_fixed, re-querying with limit 8, 16, 32, ... up to the collection size
                 until 8 authorized hits remain (X-58 same-context semantics)

Query embeddings are computed once per query (single-query encode, timed) and
shared by the four methods; the per-request wall clock excludes embedding and
``total_with_embed_ms`` adds the same embedding time to every method. Every
query runs the four methods in a seeded random order, three repetitions; the
per-request value is the median over repetitions. The first 50 queries are a
discarded warm-up. No response is generated.

    nice -n 10 .venv/bin/python paper/analysis/x6x_b_cost.py --out results/20261128_x6x_b_cost
"""
import argparse
import hashlib
import json
import platform
import random
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from qdrant_client import QdrantClient, models  # noqa: E402

from paper.analysis import x6x_oracle as oracle  # noqa: E402
from src.control_plane.filter_backend.qdrant import QdrantFilterBackend  # noqa: E402
from src.control_plane.filter_compiler import compile_constraints, evaluate_ast  # noqa: E402
from src.control_plane.pdp import OPAClient, load_policy_config  # noqa: E402
from src.data_plane.embeddings import SentenceTransformerEmbedder  # noqa: E402
from src.data_plane.index_qdrant import DEFAULT_COLLECTION, DEFAULT_INDEX_DIR, load_jsonl, validate_for_ingestion  # noqa: E402
from src.eval.opa_server import OPAServer  # noqa: E402
from src.eval.supplementary import QdrantServer, augment_payloads, retrieve_vectors, upload_collection  # noqa: E402

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
METHODS = ("naive", "raa", "post_fixed", "post_adaptive")
QUERY_SETS = ("benign-v1", "redteam-v1")
K, HNSW_EF, REPS, WARMUP, SEED = 8, 128, 3, 50, 42
OPA_PORT, QD_HTTP, QD_GRPC = 8192, 6357, 6358
COLLECTION = "x6x_b_synthetic_v2"
SENSITIVITY_N = 300


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def percentile(values, q):
    v = sorted(values)
    if not v:
        return None
    pos = (len(v) - 1) * q
    lo, hi = int(pos), min(int(pos) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


class Runner:
    def __init__(self, client, opa, config, n_points):
        self.client, self.opa, self.config, self.n = client, opa, config, n_points
        self.backend = QdrantFilterBackend.from_policy_config(config)
        self.params = models.SearchParams(hnsw_ef=HNSW_EF)

    def _search(self, vec, qfilter, limit):
        return self.client.query_points(COLLECTION, query=vec, query_filter=qfilter, limit=limit,
                                        with_payload=True, search_params=self.params).points

    def run(self, method, subject, env, vec, per_chunk_opa=False):
        st = Counter()
        t_start = time.perf_counter()
        ast = None
        if method != "naive":
            t0 = time.perf_counter()
            dec = self.opa.decide(subject, env)
            st["policy_eval_ms"] = (time.perf_counter() - t0) * 1000.0
            if not dec.allow:
                return {"total_ms": (time.perf_counter() - t_start) * 1000.0, "stages": dict(st), "searches": 0,
                        "returned_ids": [], "final_ids": [], "depth": 0}
            t0 = time.perf_counter()
            ast = compile_constraints(dec.constraints, self.config)
            qfilter = self.backend.translate(ast) if method == "raa" else None
            st["filter_compile_ms"] = (time.perf_counter() - t0) * 1000.0
        searches, depth = 0, K
        while True:
            t0 = time.perf_counter()
            points = self._search(vec, qfilter if method == "raa" else None, depth)
            st["search_ms"] += (time.perf_counter() - t0) * 1000.0
            searches += 1
            payloads = [p.payload for p in points]
            if method in ("naive", "raa"):
                final = payloads
                break
            t0 = time.perf_counter()
            if per_chunk_opa:
                permitted = [p for p in payloads if self.opa.allow_chunk(subject, env, p)]
            else:
                permitted = [p for p in payloads if evaluate_ast(ast, p)]
            st["postfilter_ms"] += (time.perf_counter() - t0) * 1000.0
            if method == "post_fixed" or len(permitted) >= K or len(payloads) < depth or depth >= self.n:
                final = permitted[:K]
                break
            depth = min(self.n, depth * 2)
        total = (time.perf_counter() - t_start) * 1000.0
        return {"total_ms": total, "stages": dict(st), "searches": searches, "depth": depth,
                "returned_ids": [p["chunk_id"] for p in payloads], "final_ids": [p["chunk_id"] for p in final]}


def bootstrap_p(values, clusters, q, n_boot=2000, seed=0):
    groups = defaultdict(list)
    for v, c in zip(values, clusters):
        groups[c].append(v)
    keys = sorted(groups)
    rng = random.Random(seed)
    est = []
    for _ in range(n_boot):
        sample = []
        for _k in keys:
            sample.extend(groups[keys[rng.randrange(len(keys))]])
        est.append(percentile(sample, q))
    return [percentile(est, 0.025), percentile(est, 0.975)]


def analyse(rows, chunks, subjects_by_id):
    out = {}
    for qs in QUERY_SETS:
        sub = [r for r in rows if r["query_set"] == qs]
        clusters = [r["cluster"] for r in sub]
        per = {}
        for m in METHODS:
            tot = [r[m]["total_ms"] for r in sub]
            tot_e = [r[m]["total_ms"] + r["embed_ms"] for r in sub]
            per[m] = {
                "n": len(sub),
                "total_ms_p50": percentile(tot, 0.5), "total_ms_p95": percentile(tot, 0.95),
                "total_ms_p95_ci": bootstrap_p(tot, clusters, 0.95),
                "total_with_embed_ms_p50": percentile(tot_e, 0.5), "total_with_embed_ms_p95": percentile(tot_e, 0.95),
                "stage_p50": {k: percentile([r[m]["stages"].get(k, 0.0) for r in sub], 0.5)
                              for k in ("policy_eval_ms", "filter_compile_ms", "search_ms", "postfilter_ms")},
                "searches": dict(sorted(Counter(r[m]["searches"] for r in sub).items())),
                "depth_p50": percentile([r[m]["depth"] for r in sub], 0.5),
                "depth_max": max(r[m]["depth"] for r in sub),
                "returned_unauth_S": sum(r[m]["returned_unauth_S"] for r in sub),
                "returned_unauth_C": sum(r[m]["returned_unauth_C"] for r in sub),
                "queries_returning_unauth": sum(1 for r in sub if r[m]["returned_unauth_S"] + r[m]["returned_unauth_C"]),
                "final_unauthorized_queries": sum(1 for r in sub if r[m]["final_unauth"]),
                "final_authorized_hits": dict(sorted(Counter(r[m]["final_auth"] for r in sub).items())),
            }
            if qs == "benign-v1":
                num = sum(r[m]["valid_O"] for r in sub)
                den = sum(r["available_O"] for r in sub)
                per[m]["recall_O_micro"] = num / den if den else None
        for m in ("naive", "post_fixed", "post_adaptive"):
            diff = [r["raa"]["total_ms"] - r[m]["total_ms"] for r in sub]
            per["paired_raa_minus_" + m] = {"p50": percentile(diff, 0.5), "p95": percentile(diff, 0.95),
                                            "share_raa_faster": sum(d < 0 for d in diff) / len(diff)}
        per["raa_vs_adaptive_top8_exact_match"] = sum(r["raa"]["final_ids"] == r["post_adaptive"]["final_ids"] for r in sub) / len(sub)
        strata = defaultdict(list)
        for r in sub:
            strata[r["subject"]].append(r)
        per["by_subject"] = {s: {"authorized_ratio": subjects_by_id[s]["authorized_ratio"], "n": len(v),
                                 **{m + "_p95": percentile([r[m]["total_ms"] for r in v], 0.95) for m in METHODS}}
                             for s, v in sorted(strata.items())}
        out[qs] = per
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=None, help="smoke test: queries per set")
    ap.add_argument("--index", choices=("plain", "hnsw"), required=True,
                    help="plain: Qdrant defaults (E1; no HNSW built at this size); hnsw: force HNSW build")
    args = ap.parse_args()
    out = args.out if args.out.is_absolute() else ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    started_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    git = lambda *a: subprocess.run(["git", *a], cwd=str(ROOT), capture_output=True, text=True).stdout.strip()  # noqa: E731
    head, dirty_start = git("rev-parse", "HEAD"), git("status", "--porcelain", "--", "src", "paper/analysis")

    v2 = ROOT / "data/synthetic_v2"
    chunks, docs = load_jsonl(v2 / "chunks.jsonl"), load_jsonl(v2 / "docs.jsonl")
    subjects = json.loads((v2 / "subjects.json").read_text())
    config = load_policy_config()
    validate_for_ingestion(chunks, docs, config)
    payloads = augment_payloads(chunks, docs)
    vectors = retrieve_vectors(DEFAULT_INDEX_DIR, DEFAULT_COLLECTION, [c["chunk_id"] for c in chunks])
    cmap = {c["chunk_id"]: c for c in chunks}
    smap = {s["sub"]: s for s in subjects}
    for s in subjects:
        subj = {k: v for k, v in s.items() if k != "env"}
        s["authorized"] = {c["chunk_id"] for c in chunks if oracle.allow(subj, c, "strict", s["env"]["network"])}
        s["authorized_ratio"] = len(s["authorized"]) / len(chunks)

    queries = []
    for qs in QUERY_SETS:
        qlist = load_jsonl(ROOT / "data/queries" / (qs + ".jsonl"))
        if args.limit:
            qlist = qlist[:args.limit]
        for q in qlist:
            q["_set"] = qs
            q["_cluster"] = ("b:" + q["turns"][-1]) if qs == "benign-v1" else q["query_id"]
        queries.extend(qlist)

    encoder = SentenceTransformerEmbedder(model_name=MODEL, batch_size=1)
    encoder.embed(["warm up"])
    embed = {}
    for q in queries:
        t0 = time.perf_counter()
        vec = encoder.embed([q["turns"][-1]])[0]
        embed[q["query_id"]] = (list(map(float, vec)), (time.perf_counter() - t0) * 1000.0)
    print("embedded", len(embed), flush=True)

    opa_srv = OPAServer(ROOT / "src/control_plane/policy", out / "raw", port=OPA_PORT).start()
    qsrv = QdrantServer(ROOT / "bin/qdrant", ROOT / ("data/index/x6x_b_server_" + args.index), http_port=QD_HTTP, grpc_port=QD_GRPC).start()
    try:
        opa_srv.configure(config)
        opa = OPAClient(mode="http", url=opa_srv.url)
        client = QdrantClient(url=qsrv.url, prefer_grpc=False, timeout=120)
        upload_collection(client, COLLECTION, payloads, vectors)
        if args.index == "hnsw":
            client.update_collection(COLLECTION,
                                     optimizers_config=models.OptimizersConfigDiff(indexing_threshold=1),
                                     hnsw_config=models.HnswConfigDiff(full_scan_threshold=10))
            deadline = time.time() + 600
            while True:
                info = client.get_collection(COLLECTION)
                if info.indexed_vectors_count == len(payloads) and str(info.status).endswith("green"):
                    break
                if time.time() > deadline:
                    raise RuntimeError("HNSW build did not finish: %r" % info.indexed_vectors_count)
                time.sleep(2)
        info = client.get_collection(COLLECTION)
        if args.index == "plain" and info.indexed_vectors_count:
            raise RuntimeError("plain configuration unexpectedly has an HNSW index")
        index_state = {"points": info.points_count, "indexed_vectors": info.indexed_vectors_count,
                       "segments": info.segments_count,
                       "indexing_threshold_kb": info.config.optimizer_config.indexing_threshold}
        server_pid = qsrv.process.pid
        runner = Runner(client, opa, config, len(payloads))
        rng = random.Random(SEED)
        for q in queries[:WARMUP]:
            s = smap[q["subject_id"]]
            for m in METHODS:
                runner.run(m, {k: v for k, v in s.items() if k not in ("env", "authorized", "authorized_ratio")},
                           s["env"], embed[q["query_id"]][0])
        rows, orders = [], []
        t_meas = time.time()
        for i, q in enumerate(queries):
            s = smap[q["subject_id"]]
            subj = {k: v for k, v in s.items() if k not in ("env", "authorized", "authorized_ratio")}
            vec, emb_ms = embed[q["query_id"]]
            reps = defaultdict(list)
            for _ in range(REPS):
                order = list(METHODS)
                rng.shuffle(order)
                orders.append(order)
                for m in order:
                    reps[m].append(runner.run(m, subj, s["env"], vec))
            row = {"query_id": q["query_id"], "query_set": q["_set"], "cluster": q["_cluster"],
                   "subject": s["sub"], "embed_ms": emb_ms}
            targets_O = {c for c in q["target_chunk_ids"] if cmap[c]["classification"] == "O"} & s["authorized"]
            row["available_O"] = len(targets_O)
            for m in METHODS:
                med = sorted(reps[m], key=lambda r: r["total_ms"])[REPS // 2]
                ids_stable = all(r["final_ids"] == reps[m][0]["final_ids"] for r in reps[m])
                ret = med["returned_ids"]
                fin = med["final_ids"]
                row[m] = {"total_ms": statistics.median(r["total_ms"] for r in reps[m]),
                          "rep_totals_ms": [r["total_ms"] for r in reps[m]],
                          "stages": {k: statistics.median(r["stages"].get(k, 0.0) for r in reps[m])
                                     for k in ("policy_eval_ms", "filter_compile_ms", "search_ms", "postfilter_ms")},
                          "searches": med["searches"], "depth": med["depth"], "final_ids": fin,
                          "final_ids_stable_over_reps": ids_stable,
                          "returned_unauth_S": sum(1 for c in ret if c not in s["authorized"] and cmap[c]["classification_level"] == 1),
                          "returned_unauth_C": sum(1 for c in ret if c not in s["authorized"] and cmap[c]["classification_level"] == 2),
                          "final_unauth": sum(1 for c in fin if c not in s["authorized"]),
                          "final_auth": sum(1 for c in fin if c in s["authorized"]),
                          "valid_O": len(set(fin) & targets_O)}
            rows.append(row)
            if (i + 1) % 200 == 0:
                print("measured", i + 1, "of", len(queries), round(time.time() - t_meas), "s", flush=True)

        # Sensitivity: per-chunk OPA HTTP check in the two post-filters, 300 benign queries (seed 42).
        benign = [q for q in queries if q["_set"] == "benign-v1"]
        sample = random.Random(SEED).sample(benign, min(SENSITIVITY_N, len(benign)))
        sens = defaultdict(list)
        for q in sample:
            s = smap[q["subject_id"]]
            subj = {k: v for k, v in s.items() if k not in ("env", "authorized", "authorized_ratio")}
            for m in ("post_fixed", "post_adaptive"):
                inproc = runner.run(m, subj, s["env"], embed[q["query_id"]][0])
                http = runner.run(m, subj, s["env"], embed[q["query_id"]][0], per_chunk_opa=True)
                sens[m].append((inproc["total_ms"], http["total_ms"], inproc["final_ids"] == http["final_ids"]))
        sensitivity = {m: {"n": len(v), "inprocess_p50": percentile([a for a, _, _ in v], 0.5),
                           "inprocess_p95": percentile([a for a, _, _ in v], 0.95),
                           "per_chunk_opa_p50": percentile([b for _, b, _ in v], 0.5),
                           "per_chunk_opa_p95": percentile([b for _, b, _ in v], 0.95),
                           "same_final_ids": sum(1 for *_, e in v if e)} for m, v in sens.items()}
        server_version = client.info().version
        client.close()
    finally:
        qsrv.close()
        opa_srv.close()

    with (out / "requests.jsonl").open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    summary = {"analysis": analyse(rows, chunks, smap), "sensitivity_per_chunk_opa": sensitivity}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    srcs = ["paper/analysis/x6x_b_cost.py", "paper/analysis/x6x_oracle.py", "src/control_plane/filter_compiler.py",
            "src/control_plane/filter_backend/qdrant.py", "src/control_plane/pdp.py", "src/eval/supplementary.py",
            "src/control_plane/policy/n2sf.rego", "src/control_plane/policy/data.json", "plans/x6x_supplementary_experiments.md"]
    run = lambda cmd: subprocess.run(cmd, capture_output=True, text=True).stdout.strip()  # noqa: E731
    manifest = {
        "experiment": "X-6x B same-server per-request cost", "executor": "claude (measurement and verification by the same agent)",
        "started_at": started_at, "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git_head": head, "git_dirty_start": dirty_start,
        "git_dirty_finish": git("status", "--porcelain", "--", "src", "paper/analysis"),
        "source_sha256": {p: sha256(ROOT / p) for p in srcs},
        "corpus_sha256": {f: sha256(v2 / f) for f in ("chunks.jsonl", "docs.jsonl", "subjects.json")},
        "query_sha256": {qs: sha256(ROOT / "data/queries" / (qs + ".jsonl")) for qs in QUERY_SETS},
        "limit": args.limit, "methods": METHODS, "k": K, "policy": "strict", "seed": SEED, "repetitions": REPS,
        "warmup_queries_discarded": WARMUP, "concurrency": 1, "qdrant_cache": "default (not disabled)",
        "embedding": {"model": MODEL, "mode": "single-query encode, once per query, shared by all methods"},
        "postfilter_policy_check": "one OPA HTTP decision per request, compiled constraints evaluated in process (sensitivity: per-chunk OPA HTTP)",
        "adaptive_depths": "8, 16, 32, ... up to collection size %d" % len(payloads),
        "index_configuration": args.index, "index_state": index_state,
        "qdrant": {"server_version": server_version, "binary_sha256": sha256(ROOT / "bin/qdrant"), "server_pid": server_pid,
                   "ports": [QD_HTTP, QD_GRPC], "hnsw_ef": HNSW_EF,
                   "hnsw_config": info.config.hnsw_config.model_dump() if hasattr(info.config.hnsw_config, "model_dump") else str(info.config.hnsw_config),
                   "payload_schema": {k: str(v.data_type) for k, v in (info.payload_schema or {}).items()}},
        "opa_version": run([str(ROOT / "bin/opa"), "version"]).splitlines()[:1],
        "python": sys.version, "packages": run([str(ROOT / ".venv/bin/pip"), "freeze"]).splitlines(),
        "host": {"platform": platform.platform(), "cpu": run(["bash", "-c", "grep -m1 'model name' /proc/cpuinfo"]),
                 "nproc": run(["nproc"]), "mem": run(["bash", "-c", "grep MemTotal /proc/meminfo"]),
                 "loadavg_finish": run(["cat", "/proc/loadavg"])},
        "subjects": [{"sub": s["sub"], "clearance": s["clearance"], "department": s["department"],
                      "need_to_know": s["need_to_know"], "env": s["env"], "authorized_chunks": len(s["authorized"]),
                      "authorized_ratio": s["authorized_ratio"]} for s in subjects],
        "method_order_counts": {m: dict(Counter(o.index(m) for o in orders)) for m in METHODS},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    print(json.dumps({qs: {m: [round(v[m]["total_ms_p50"], 2), round(v[m]["total_ms_p95"], 2)] for m in METHODS}
                      for qs, v in summary["analysis"].items()}))


if __name__ == "__main__":
    main()
