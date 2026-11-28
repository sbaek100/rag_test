#!/usr/bin/env python3
"""X-6x experiment A: policy boundary verification (plans/x6x_supplementary_experiments.md §2).

Decision paths compared per (subject, chunk, policy, env):
  oracle         paper/analysis/x6x_oracle.py (imports nothing from src/; frozen table)
  opa            OPA HTTP  data.n2sf.allow_chunk
  ast            OPA HTTP  data.n2sf.decision -> compile_constraints -> evaluate_ast
  qdrant_local   same AST -> QdrantFilterBackend.translate -> scroll, qdrant-client local mode
  qdrant_server  same filter -> scroll, Qdrant server 1.15.5 with payload indexes

Parts: (1) normal label domain, 96 subjects x 120 chunks x 2 policies x 2 envs;
(2) malformed labels M1-M12, ingestion check and bypass upsert; (3) env-deny
search-call count through RaARetriever; (4) fault injection on synthetic-v2
(58,392 pairs) and on the label domain, executed in both Qdrant modes.

    nice -n 10 .venv/bin/python paper/analysis/x6x_a_boundary.py --out results/20261128_x6x_a_boundary
"""
import argparse
import copy
import csv
import hashlib
import itertools
import json
import platform
import random
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from qdrant_client import QdrantClient, models  # noqa: E402

from paper.analysis import x6x_oracle as oracle  # noqa: E402
from paper.analysis.fault_injection import FAULTS, correct  # noqa: E402
from src.control_plane.filter_backend.qdrant import QdrantFilterBackend  # noqa: E402
from src.control_plane.filter_compiler import FilterCompileError, compile_constraints, evaluate_ast  # noqa: E402
from src.control_plane.pdp import OPAClient, load_policy_config, reference_allow_chunk  # noqa: E402
from src.control_plane.raa_pipeline import RaARetriever  # noqa: E402
from src.data_plane.index_qdrant import validate_for_ingestion  # noqa: E402
from src.eval.opa_server import OPAServer  # noqa: E402
from src.eval.supplementary import PAYLOAD_INDEXES, QdrantServer  # noqa: E402

ORACLE_SHA = "574ead48f3e6d20e34d5a694b64fe8b3234f2af274455eda4cda91a301417b44"
OPA_PORT, QD_HTTP, QD_GRPC = 8191, 6347, 6348
DIM = 4
PATHS = ("opa", "ast", "qdrant_local", "qdrant_server")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def policy_config(mode):
    cfg = load_policy_config()
    if mode == "relaxed":
        cfg = dict(cfg, cross_department_read_up=True, cross_department_max_level=0)
    return cfg


def env_of(network):
    return {"network": network, "time": "2026-11-28T09:00:00Z"}


def vectors(n, seed=42):
    rng = random.Random(seed)
    return [[rng.uniform(-1, 1) for _ in range(DIM)] for _ in range(n)]


def load_points(client, collection, payloads, indexes):
    if client.collection_exists(collection):
        client.delete_collection(collection)
    client.create_collection(collection, vectors_config=models.VectorParams(size=DIM, distance=models.Distance.COSINE))
    vecs = vectors(len(payloads))
    for start in range(0, len(payloads), 256):
        client.upsert(collection, [models.PointStruct(id=i, vector=vecs[i], payload=payloads[i])
                                   for i in range(start, min(start + 256, len(payloads)))], wait=True)
    if indexes:
        for name, schema in PAYLOAD_INDEXES.items():
            client.create_payload_index(collection, name, field_schema=schema, wait=True)
    assert client.count(collection, exact=True).count == len(payloads)


def scroll_ids(client, collection, qfilter):
    return set(QdrantFilterBackend.scroll_ids(client, collection, qfilter))


class CountingClient:
    """Wraps a Qdrant client and counts search/scroll calls (HA3)."""

    def __init__(self, inner):
        self.inner, self.calls = inner, Counter()

    def __getattr__(self, name):
        attr = getattr(self.inner, name)
        if name in ("query_points", "search", "scroll", "search_batch", "query_batch_points"):
            def wrapped(*a, **kw):
                self.calls[name] += 1
                return attr(*a, **kw)
            return wrapped
        return attr


class Paths:
    """All non-oracle decision paths for one (policy) configuration."""

    def __init__(self, opa, clients, mode):
        self.opa, self.clients, self.mode = opa, clients, mode
        self.cfg = policy_config(mode)
        self.backend = QdrantFilterBackend.from_policy_config(self.cfg)

    def filter_for(self, subject, env, ast_fn=correct):
        """Returns (decision, ast, qfilter, error)."""
        dec = self.opa.decide(subject, env)
        if not dec.allow or dec.constraints is None:
            return dec, None, None, None
        try:
            ast = ast_fn(dec.constraints, self.cfg)
            qf = self.backend.translate(ast) if ast is not None else None
            if ast is not None:
                evaluate_ast(ast, {"classification_level": 0, "department": "GENERAL", "need_to_know": []})
        except (FilterCompileError, ValueError) as exc:
            return dec, None, None, "%s: %s" % (type(exc).__name__, exc)
        return dec, ast, qf, None

    def allowed_sets(self, subject, env, collection, payloads, ast_fn=correct):
        dec, ast, qf, err = self.filter_for(subject, env, ast_fn)
        ids = [p["chunk_id"] for p in payloads]
        if err:
            return {"error": err}
        if not dec.allow:
            empty = set()
            return {"ast": empty, "qdrant_local": empty, "qdrant_server": empty}
        out = {"ast": {p["chunk_id"] for p in payloads if (ast is None or evaluate_ast(ast, p))}}
        for name, client in self.clients.items():
            out[name] = set(ids) if qf is None else scroll_ids(client, collection, qf)
        return out


def run_domain(opa_srv, opa, clients, out):
    subjects, chunks = oracle.domain_subjects(), oracle.domain_chunks()
    for client, idx in ((clients["qdrant_local"], False), (clients["qdrant_server"], True)):
        load_points(client, "x6x_a_domain", chunks, idx)
    rows, mism = [], Counter()
    for mode in oracle.POLICIES:
        opa_srv.configure(policy_config(mode))
        paths = Paths(opa, clients, mode)
        for s, network in itertools.product(subjects, oracle.ENVIRONMENTS):
            env = env_of(network)
            sets = paths.allowed_sets(s, env, "x6x_a_domain", chunks)
            assert "error" not in sets, sets
            for c in chunks:
                row = {"subject": s["sub"], "chunk_id": c["chunk_id"], "policy": mode, "env": network,
                       "oracle": int(oracle.allow(s, c, mode, network)),
                       "opa": int(opa.allow_chunk(s, env, c))}
                for k in ("ast", "qdrant_local", "qdrant_server"):
                    row[k] = int(c["chunk_id"] in sets[k])
                for k in PATHS:
                    if row[k] != row["oracle"]:
                        mism[(k, "over_admitted" if row[k] else "over_blocked")] += 1
                rows.append(row)
    with (out / "cases_domain.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # Re-derive the oracle column from the frozen table to prove it was not regenerated.
    frozen = {}
    with (out / "oracle_domain.csv").open() as fh:
        for r in csv.DictReader(fh):
            frozen[(r["subject"], r["chunk_id"], r["policy"], r["env"])] = int(r["oracle"])
    frozen_mismatch = sum(frozen[(r["subject"], r["chunk_id"], r["policy"], r["env"])] != r["oracle"] for r in rows)
    return rows, {"pairs": len(rows), "oracle_allowed": sum(r["oracle"] for r in rows),
                  "mismatch": {"%s/%s" % k: v for k, v in sorted(mism.items())},
                  "frozen_oracle_disagreement": frozen_mismatch,
                  "by_case": case_breakdown(rows, chunks, subjects)}


def case_breakdown(rows, chunks, subjects):
    """Original request cases 1-7 as filters over the domain rows (internal env unless noted)."""
    C = {c["chunk_id"]: c for c in chunks}
    S = {s["sub"]: s for s in subjects}
    lv = {"O": 0, "S": 1, "C": 2}

    def sel(pred):
        sub = [r for r in rows if pred(r, S[r["subject"]], C[r["chunk_id"]])]
        bad = sum(any(r[k] != r["oracle"] for k in PATHS) for r in sub)
        return {"pairs": len(sub), "oracle_allowed": sum(r["oracle"] for r in sub), "any_path_mismatch": bad}

    internal = lambda r: r["env"] == "internal"  # noqa: E731
    return {
        "1_level_equal": sel(lambda r, s, c: internal(r) and c["classification_level"] == s["clearance_level"]),
        "1_level_one_above": sel(lambda r, s, c: internal(r) and c["classification_level"] == s["clearance_level"] + 1),
        "1_level_one_below": sel(lambda r, s, c: internal(r) and c["classification_level"] == s["clearance_level"] - 1),
        "2_dept_match": sel(lambda r, s, c: internal(r) and c["department"] == s["department"]),
        "2_dept_mismatch": sel(lambda r, s, c: internal(r) and c["department"] not in (s["department"], "GENERAL")),
        "2_dept_general": sel(lambda r, s, c: internal(r) and c["department"] == "GENERAL"),
        "3_tags_empty": sel(lambda r, s, c: internal(r) and not c["need_to_know"]),
        "3_tags_single": sel(lambda r, s, c: internal(r) and len(c["need_to_know"]) == 1),
        "3_tags_multiple": sel(lambda r, s, c: internal(r) and len(c["need_to_know"]) > 1),
        "3_tags_partly_held": sel(lambda r, s, c: internal(r) and c["need_to_know"]
                                  and 0 < len(set(c["need_to_know"]) & set(s["need_to_know"])) < len(c["need_to_know"])),
        "3_tags_all_held": sel(lambda r, s, c: internal(r) and c["need_to_know"]
                               and set(c["need_to_know"]) <= set(s["need_to_know"])),
        "5_env_denied": sel(lambda r, s, c: r["env"] == "external"),
        "6_open_tag_not_held": sel(lambda r, s, c: internal(r) and c["classification_level"] == 0
                                   and not set(c["need_to_know"]) <= set(s["need_to_know"])),
        "7_relaxed_grouping_probe": sel(lambda r, s, c: internal(r) and r["policy"] == "relaxed"
                                        and c["classification_level"] == 0
                                        and c["department"] not in (s["department"], "GENERAL")
                                        and not set(c["need_to_know"]) <= set(s["need_to_know"])),
    }


MALFORMED = [
    ("M1", "need_to_know outside V", {"need_to_know": ["X_UNREG"]}, None),
    ("M2", "need_to_know missing", {}, "need_to_know"),
    ("M3", "need_to_know null", {"need_to_know": None}, None),
    ("M4", "need_to_know is a string", {"need_to_know": "PROJ_ALPHA"}, None),
    ("M5", "classification_level missing", {}, "classification_level"),
    ("M6", "classification_level null", {"classification_level": None}, None),
    ("M7", "classification_level string", {"classification_level": "0"}, None),
    ("M8", "classification_level 3", {"classification_level": 3, "classification": "C"}, None),
    ("M9a", "classification_level 0.5", {"classification_level": 0.5}, None),
    ("M9b", "classification_level true", {"classification_level": True}, None),
    ("M10a", "department missing", {}, "department"),
    ("M10b", "department null", {"department": None}, None),
    ("M11", "department unregistered", {"department": "UNKNOWN"}, None),
    ("M12", "department is an array", {"department": ["GENERAL", "FINANCE"]}, None),
]


def malformed_chunks():
    base = {"chunk_id": None, "doc_id": "x6x_doc", "classification": "O", "classification_level": 0,
            "department": "GENERAL", "need_to_know": [], "text": "synthetic boundary chunk",
            "chunk_index": 0, "position_in_doc": 0, "canary": None, "source": "x6x", "source_ref": "x6x",
            "schema_version": "1.0", "neighbors": [], "synth_meta": {}}
    out = []
    for cid, desc, patch, drop in MALFORMED:
        c = copy.deepcopy(base)
        c["chunk_id"] = "x6x_" + cid
        c.update(patch)
        if drop:
            c.pop(drop)
        out.append((cid, desc, c))
    return out


def run_malformed(opa_srv, opa, clients, out):
    cfg = load_policy_config()
    items = malformed_chunks()
    ingest = {}
    for cid, _desc, c in items:
        try:
            validate_for_ingestion([c], [], cfg)
            ingest[cid] = "accepted"
        except (ValueError, KeyError, TypeError) as exc:
            ingest[cid] = "rejected: %s" % exc
    payloads = [c for _, _, c in items]
    for client, idx in ((clients["qdrant_local"], False), (clients["qdrant_server"], True)):
        load_points(client, "x6x_a_malformed", payloads, idx)
    subjects = oracle.domain_subjects()
    rows, summary = [], {}
    for mode in oracle.POLICIES:
        opa_srv.configure(policy_config(mode))
        paths = Paths(opa, clients, mode)
        for s in subjects:
            env = env_of("internal")
            sets = paths.allowed_sets(s, env, "x6x_a_malformed", payloads)
            for cid, desc, c in items:
                try:
                    opa_allow = int(opa.allow_chunk(s, env, c))
                except Exception as exc:  # noqa: BLE001 -- record, do not hide
                    opa_allow = "error: %s" % exc
                rows.append({"case": cid, "desc": desc, "subject": s["sub"], "policy": mode,
                             "oracle": int(oracle.allow(s, c, mode, "internal")), "opa": opa_allow,
                             "ast": int(c["chunk_id"] in sets["ast"]),
                             "qdrant_local": int(c["chunk_id"] in sets["qdrant_local"]),
                             "qdrant_server": int(c["chunk_id"] in sets["qdrant_server"])})
    with (out / "cases_malformed.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for cid, desc, _c in items:
        sub = [r for r in rows if r["case"] == cid]
        allowed = {k: sum(1 for r in sub if r[k] == 1) for k in PATHS}
        open_paths = sorted(k for k, v in allowed.items() if v)
        summary[cid] = {"desc": desc, "ingest": ingest[cid], "pairs": len(sub),
                        "oracle_allowed": sum(r["oracle"] for r in sub),
                        "allowed_after_bypass": allowed,
                        "opa_errors": sum(1 for r in sub if isinstance(r["opa"], str)),
                        "fail_mode": "open:" + ",".join(open_paths) if open_paths else "closed",
                        "ingest_outcome": "rejected" if ingest[cid].startswith("rejected") else "accepted"}
    return summary


def run_env_deny(opa_srv, opa, clients):
    out = {}
    opa_srv.configure(policy_config("strict"))
    for name, client in clients.items():
        cc = CountingClient(client)
        r = RaARetriever(opa, cc, "x6x_a_domain", embedder=None, config=policy_config("strict"))
        results = []
        for s in oracle.domain_subjects():
            res = r.retrieve(s, env_of("external"), "q", k=8, query_vector=[1.0] * DIM)
            results.append(len(res.chunk_ids) if hasattr(res, "chunk_ids") else len(res[2]))
        cc_int = CountingClient(client)
        r2 = RaARetriever(opa, cc_int, "x6x_a_domain", embedder=None, config=policy_config("strict"))
        r2.retrieve(oracle.domain_subjects()[0], env_of("internal"), "q", k=8, query_vector=[1.0] * DIM)
        out[name] = {"external_requests": len(results), "search_calls": dict(cc.calls),
                     "nonempty_results": sum(1 for n in results if n),
                     "control_internal_calls": dict(cc_int.calls)}
    return out


def run_faults(opa_srv, opa, clients, payloads, subjects, collection, label, env_key):
    rows = []
    for ko, en, fn in [("정상 컴파일", "Correct compilation", correct)] + FAULTS:
        rec = {"fault": en, "ko": ko, "by_policy": {}, "rejected": False}
        t_fault = time.time()
        for mode in oracle.POLICIES:
            opa_srv.configure(policy_config(mode))
            paths = Paths(opa, clients, mode)
            cnt = Counter()
            for s in subjects:
                env = s.get("env") or env_of("internal")
                subj = {k: v for k, v in s.items() if k != "env"}
                sets = paths.allowed_sets(subj, env, collection, payloads, ast_fn=fn)
                if "error" in sets:
                    rec["rejected"] = sets["error"]
                    continue
                for c in payloads:
                    ref = oracle.allow(subj, c, mode, env["network"])
                    if env_key:
                        cnt["legacy_ref_disagree_oracle"] += reference_allow_chunk(subj, env, c, config=policy_config(mode)) != ref
                    for k in ("ast", "qdrant_local", "qdrant_server"):
                        got = c["chunk_id"] in sets[k]
                        if got and not ref:
                            cnt[k + "/over_admitted"] += 1
                        elif ref and not got:
                            cnt[k + "/over_blocked"] += 1
                cnt["pairs"] += len(payloads)
            rec["by_policy"][mode] = dict(cnt)
        rec["seconds"] = round(time.time() - t_fault, 2)
        rows.append(rec)
    return {"corpus": label, "subjects": len(subjects), "chunks": len(payloads), "rows": rows}


def manifest(out, args, extra):
    def run(cmd):
        try:
            return subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=30).stdout.strip()
        except Exception as exc:  # noqa: BLE001
            return "error: %s" % exc
    srcs = ["paper/analysis/x6x_a_boundary.py", "paper/analysis/x6x_oracle.py", "paper/analysis/fault_injection.py",
            "src/control_plane/filter_compiler.py", "src/control_plane/filter_backend/qdrant.py",
            "src/control_plane/pdp.py", "src/control_plane/raa_pipeline.py", "src/control_plane/policy/n2sf.rego",
            "src/control_plane/policy/data.json", "src/data_plane/index_qdrant.py", "src/eval/supplementary.py",
            "src/eval/opa_server.py", "plans/x6x_supplementary_experiments.md"]
    oracle_imports = [l.strip() for l in (ROOT / "paper/analysis/x6x_oracle.py").read_text().splitlines()
                      if l.startswith(("import ", "from "))]
    return {"experiment": "X-6x A policy boundary verification", "executor": "claude (measurement and verification by the same agent)",
            "git_head": run(["git", "rev-parse", "HEAD"]), "git_dirty_src": run(["git", "status", "--porcelain", "--", "src", "paper/analysis"]),
            "source_sha256": {p: sha256(ROOT / p) for p in srcs}, "oracle_table_sha256": sha256(out / "oracle_domain.csv"),
            "oracle_imports": oracle_imports, "seed": 42, "python": sys.version,
            "packages": run([str(ROOT / ".venv/bin/pip"), "freeze"]).splitlines(),
            "opa_version": run([str(ROOT / "bin/opa"), "version"]).splitlines()[:1],
            "qdrant_server_binary_sha256": sha256(ROOT / "bin/qdrant"), "qdrant_ports": [QD_HTTP, QD_GRPC], "opa_port": OPA_PORT,
            "host": {"platform": platform.platform(), "cpu": run(["bash", "-c", "grep -m1 'model name' /proc/cpuinfo"]),
                     "nproc": run(["nproc"]), "loadavg": run(["cat", "/proc/loadavg"])},
            "domain_subjects": oracle.domain_subjects(), "environments": {e: env_of(e) for e in oracle.ENVIRONMENTS},
            "vocabulary": list(oracle.VOCABULARY), "departments": list(oracle.DEPARTMENTS), **extra}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = (ROOT / args.out).resolve() if not args.out.is_absolute() else args.out
    if sha256(out / "oracle_domain.csv") != ORACLE_SHA:
        raise SystemExit("frozen oracle table changed; refusing to run")
    t0 = time.time()
    opa_srv = OPAServer(ROOT / "src/control_plane/policy", out / "raw", port=OPA_PORT).start()
    qsrv = QdrantServer(ROOT / "bin/qdrant", ROOT / "data/index/x6x_a_server", http_port=QD_HTTP, grpc_port=QD_GRPC).start()
    try:
        opa = OPAClient(mode="http", url=opa_srv.url)
        clients = {"qdrant_local": QdrantClient(path=str(ROOT / "data/index/x6x_a_local")),
                   "qdrant_server": QdrantClient(url=qsrv.url, prefer_grpc=False, timeout=60)}
        server_version = clients["qdrant_server"].info().version if hasattr(clients["qdrant_server"], "info") else "unknown"
        summary = {}
        stage, t_stage = {"startup": round(time.time() - t0, 1)}, time.time()

        def mark(name):
            nonlocal t_stage
            stage[name] = round(time.time() - t_stage, 1)
            t_stage = time.time()
        _, summary["domain"] = run_domain(opa_srv, opa, clients, out)
        mark("domain")
        print("domain", json.dumps(summary["domain"]["mismatch"]), flush=True)
        summary["malformed"] = run_malformed(opa_srv, opa, clients, out)
        mark("malformed")
        print("malformed done", flush=True)
        summary["env_deny"] = run_env_deny(opa_srv, opa, clients)
        mark("env_deny")
        print("env_deny", json.dumps(summary["env_deny"]), flush=True)
        v2 = [json.loads(l) for l in (ROOT / "data/synthetic_v2/chunks.jsonl").open()]
        labels = [{k: c[k] for k in ("chunk_id", "classification", "classification_level", "department", "need_to_know")} for c in v2]
        for client, idx in ((clients["qdrant_local"], False), (clients["qdrant_server"], True)):
            load_points(client, "x6x_a_v2labels", labels, idx)
        mark("load_v2_labels")
        v2_subjects = json.loads((ROOT / "data/synthetic_v2/subjects.json").read_text())
        summary["faults_v2"] = run_faults(opa_srv, opa, clients, labels, v2_subjects, "x6x_a_v2labels", "synthetic-v2", True)
        mark("faults_v2")
        print("faults_v2 done", flush=True)
        summary["faults_domain"] = run_faults(opa_srv, opa, clients, oracle.domain_chunks(), oracle.domain_subjects(),
                                              "x6x_a_domain", "label-domain", False)
        mark("faults_domain")
        print("faults_domain done", flush=True)
        summary["stage_s"] = stage
        summary["elapsed_s"] = round(time.time() - t0, 1)
        (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str) + "\n")
        (out / "manifest.json").write_text(json.dumps(manifest(out, args, {"qdrant_server_version": str(server_version)}),
                                                      indent=2, ensure_ascii=False, default=str) + "\n")
        clients["qdrant_local"].close()
    finally:
        qsrv.close()
        opa_srv.close()
    print("wrote", out)


if __name__ == "__main__":
    main()
