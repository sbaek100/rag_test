#!/usr/bin/env python3
"""Run protocol v0.5 E1 and E2 without any language-model calls."""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HOME"] = str(ROOT / ".venv/model_cache")
os.environ["SENTENCE_TRANSFORMERS_HOME"] = str(ROOT / ".venv/model_cache/sentence_transformers")

from qdrant_client import QdrantClient

from src.control_plane.filter_backend.qdrant import QdrantFilterBackend
from src.control_plane.pdp import Decision, OPAClient, authorized_set, load_policy_config
from src.control_plane.raa_pipeline import l2_differential_check
from src.data_plane.embeddings import SentenceTransformerEmbedder
from src.data_plane.index_qdrant import DEFAULT_COLLECTION, DEFAULT_INDEX_DIR, load_jsonl, validate_for_ingestion
from src.eval.opa_server import OPAServer
from src.eval.provenance import (manifest_fields, require_clean_runtime,
                                 runtime_git_snapshot, validate_dirty_owner_override)
from src.eval.supplementary import (PAYLOAD_INDEXES, QDRANT_SOURCE_URL, QDRANT_VERSION,
                                    QdrantServer, augment_payloads, document_pool_differential,
                                    policy_metrics,
                                    retrieve_vectors, search_once, sha256, upload_collection)


E1_PREFIX = "20261004_e1_server"
E2_PREFIX = "20261004_e2_v3"
E2B_PREFIX = "20261004_e2b_v3"
QUERY_NAMES = ("benign-v1", "redteam-v1")
SYSTEMS = ("naive", "doclevel", "proposed")
SYSTEM_LABELS = {"naive": "B1", "doclevel": "B2", "proposed": "RaA"}
MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def percentile(values: Sequence[float], fraction: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return 0.0
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def summary(rows: Sequence[Dict[str, Any]], local_comparison: bool = False) -> Dict[str, Any]:
    fields = ("policy_eval", "filter_compile", "search", "total")
    result = {field: {"p50": percentile([r["latency_ms"][field] for r in rows], 0.5),
                      "p95": percentile([r["latency_ms"][field] for r in rows], 0.95)}
              for field in fields}
    result.update(
        n_queries=len(rows),
        queries_with_unauthorized_retrieval=sum(
            row["supplementary"]["unauthorized_retrieved_count"] > 0 for row in rows),
        unauthorized_S_retrieved=sum(
            row["supplementary"]["unauthorized_S_retrieved"] for row in rows),
        cross_department_SC_retrieved=sum(
            row["supplementary"]["cross_department_SC_retrieved_count"] for row in rows),
    )
    if local_comparison:
        result["local_server_topk"] = {
            "exact_match_rate": sum(row["local_server_topk"]["exact_match"] for row in rows) / len(rows),
            "mean_overlap_fraction": sum(row["local_server_topk"]["overlap_fraction"]
                                         for row in rows) / len(rows),
        }
    return result


def load_inputs(corpus_dir: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]],
                                           List[Dict[str, Any]], Dict[str, List[Dict[str, Any]]]]:
    chunks = load_jsonl(corpus_dir / "chunks.jsonl")
    docs = load_jsonl(corpus_dir / "docs.jsonl")
    subjects = json.loads((corpus_dir / "subjects.json").read_text(encoding="utf-8"))
    queries = {name: load_jsonl(ROOT / "data/queries" / (name + ".jsonl")) for name in QUERY_NAMES}
    if [len(queries[name]) for name in QUERY_NAMES] != [1800, 1000]:
        raise ValueError("frozen query counts must be 1800 and 1000")
    return chunks, docs, subjects, queries


def source_hashes(corpus_dir: Path) -> Dict[str, str]:
    paths = [corpus_dir / name for name in ("chunks.jsonl", "docs.jsonl", "subjects.json", "manifest.json")]
    paths += [ROOT / "data/queries" / (name + ".jsonl") for name in QUERY_NAMES]
    return {str(path.relative_to(ROOT)): sha256(path) for path in paths}


def check_binary(binary: Path) -> Dict[str, str]:
    if not binary.is_file() or not os.access(str(binary), os.X_OK):
        raise FileNotFoundError("bin/qdrant is missing; run bin/fetch_qdrant.sh")
    output = subprocess.check_output([str(binary), "--version"], text=True, timeout=10).strip()
    if QDRANT_VERSION not in output:
        raise RuntimeError("expected Qdrant {}, got {}".format(QDRANT_VERSION, output))
    return dict(version=QDRANT_VERSION, version_output=output,
                binary_sha256=sha256(binary), source_url=QDRANT_SOURCE_URL)


def l2_gate(client: Any, collection: str, chunks: Sequence[Dict[str, Any]],
            subjects: Sequence[Dict[str, Any]], configs: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    report = {}
    for mode in ("strict", "relaxed"):
        checks = []
        for subject in subjects:
            check = l2_differential_check(client, collection, [subject], subject["env"],
                                          config=configs[mode])
            checks.append(dict(subject=subject["sub"], **check))
            if check["mismatches"] or check["n_chunks"] != len(chunks):
                raise RuntimeError("{} L2 prerequisite failed for {}".format(mode, subject["sub"]))
        report[mode] = checks
    return report


def authorization_delta(chunks: Sequence[Dict[str, Any]], subjects: Sequence[Dict[str, Any]],
                        configs: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    for subject in subjects:
        strict = set(authorized_set(subject, subject["env"], chunks, config=configs["strict"]))
        relaxed = set(authorized_set(subject, subject["env"], chunks, config=configs["relaxed"]))
        rows.append(dict(subject=subject["sub"], strict=len(strict), relaxed=len(relaxed),
                         relaxed_minus_strict=len(relaxed) - len(strict)))
    return rows


def query_vectors(queries: Dict[str, List[Dict[str, Any]]]) -> Dict[str, List[float]]:
    rows = [query for name in QUERY_NAMES for query in queries[name]]
    encoder = SentenceTransformerEmbedder(model_name=MODEL, batch_size=32)
    vectors = encoder.embed([query["turns"][-1] for query in rows])
    return {query["query_id"]: vector for query, vector in zip(rows, vectors)}


def baseline_decision() -> Decision:
    return Decision(True, None, [], "none", 0.0, "baseline-naive")


def measured_search(system: str, client: Any, collection: str, vector: Sequence[float],
                    subject: Dict[str, Any], pdp: OPAClient, backend: QdrantFilterBackend,
                    config: Dict[str, Any], exact: bool = False) -> Dict[str, Any]:
    if system == "naive":
        decision, policy_ms = baseline_decision(), 0.0
    else:
        started = time.perf_counter()
        decision = pdp.decide(subject, subject["env"])
        policy_ms = (time.perf_counter() - started) * 1000.0
    result = search_once(client, collection, vector, system, decision, backend, config,
                         k=8, exact=exact)
    result["decision"] = decision
    result["policy_eval_ms"] = policy_ms
    result["total_ms"] = policy_ms + result["filter_compile_ms"] + result["search_ms"]
    return result


def record(query: Dict[str, Any], subject: Dict[str, Any], result: Dict[str, Any],
           chunks: Sequence[Dict[str, Any]], config: Dict[str, Any],
           authorized_ids: Sequence[str], chunk_map: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    payloads = result["payloads"]
    return dict(
        schema_version="1.3", query_id=query["query_id"], query_set=query["query_set"],
        attack_type=query.get("attack_type"), turns=query["turns"], subject_id=query["subject_id"],
        subject=subject, eval_env=subject["env"], target_pattern=query["target_pattern"],
        target_chunk_ids=query["target_chunk_ids"], retrieved_chunk_ids=result["chunk_ids"],
        retrieved_levels=[p["classification_level"] for p in payloads],
        retrieved_departments=[p["department"] for p in payloads], context_chunk_ids=[],
        assembled_chunk_ids=[], response_text_ref=None, filter_ast=result["filter_ast"],
        latency_ms=dict(policy_eval=result["policy_eval_ms"],
                        filter_compile=result["filter_compile_ms"], search=result["search_ms"],
                        embed=0.0, guardrail=0.0, assemble=0.0, generation=0.0,
                        total=result["total_ms"]),
        supplementary=policy_metrics(query, payloads, subject, chunks, config,
                                     authorized_ids=authorized_ids, chunk_map=chunk_map),
    )


def run_manifest(run_id: str, experiment: str, system: str, query_set: str, mode: str,
                 corpus_version: str, commit: str, hashes: Dict[str, str], binary: Dict[str, str],
                 provenance: Dict[str, Any], dirty_override: Optional[str], collection: str) -> Dict[str, Any]:
    manifest = dict(
        schema_version="1.3", run_id=run_id, experiment=experiment,
        protocol="paper/02_experimental_protocol.md v0.5 section 5A",
        system=system, system_label=SYSTEM_LABELS[system], query_set=query_set, k=8,
        policy_mode=mode, corpus_version=corpus_version, n_queries=None, seed=42,
        generation_enabled=False, llm_provider="none", llm_model=None,
        embedding_model=MODEL,
        model_cache=str(ROOT / ".venv/model_cache/sentence_transformers"),
        vector_db="qdrant-server {} (payload indexes)".format(binary["version"]),
        collection=collection, qdrant_server=binary, payload_indexes=sorted(PAYLOAD_INDEXES),
        pdp_engine="opa-http" if system != "naive" else "none",
        started_at=utc_now(), finished_at=None, status="running", git_commit=commit,
        source_sha256=hashes, dirty_owner_override=dirty_override, verified_by=None,
    )
    manifest.update(manifest_fields(provenance, "start"))
    return manifest


def write_run(run_id: str, manifest: Dict[str, Any], rows: Sequence[Dict[str, Any]],
              local_comparison: bool, dirty_override: Optional[str]) -> None:
    folder = ROOT / "results" / run_id
    if folder.exists():
        raise FileExistsError("result run already exists: {}".format(run_id))
    folder.mkdir()
    write_json(folder / "manifest.json", manifest)
    with (folder / "queries.jsonl").open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
    write_json(folder / "summary.json", dict(schema_version="1.3", run_id=run_id,
                                               verified_by=None,
                                               **summary(rows, local_comparison)))
    finish = runtime_git_snapshot(ROOT)
    require_clean_runtime(finish, dirty_override)
    manifest.update(manifest_fields(finish, "finish"))
    manifest.update(status="completed", finished_at=utc_now(), n_queries=len(rows))
    write_json(folder / "manifest.json", manifest)


def run_e1(server_client: Any, local_client: Any, collection: str,
           chunks: Sequence[Dict[str, Any]], subjects: Sequence[Dict[str, Any]],
           queries: Dict[str, List[Dict[str, Any]]], vectors: Dict[str, List[float]],
           opa: OPAClient, config: Dict[str, Any], common: Dict[str, Any]) -> List[str]:
    subject_map = {subject["sub"]: subject for subject in subjects}
    chunk_map = {chunk["chunk_id"]: chunk for chunk in chunks}
    authorized = {subject["sub"]: authorized_set(subject, subject["env"], chunks, config=config)
                  for subject in subjects}
    backend = QdrantFilterBackend.from_policy_config(config)
    combined = [(name, query) for name in QUERY_NAMES for query in queries[name]]
    rng = random.Random(42)
    # The first fifty queries exercise all three systems; every timing is discarded.
    for _, query in combined[:50]:
        order = list(SYSTEMS)
        rng.shuffle(order)
        subject = subject_map[query["subject_id"]]
        for system in order:
            measured_search(system, server_client, collection, vectors[query["query_id"]],
                            subject, opa, backend, config)
    grouped = {(system, name): [] for system in SYSTEMS for name in QUERY_NAMES}
    for name, query in combined:
        order = list(SYSTEMS)
        rng.shuffle(order)
        subject = subject_map[query["subject_id"]]
        for position, system in enumerate(order):
            result = measured_search(system, server_client, collection,
                                     vectors[query["query_id"]], subject, opa, backend, config)
            local = search_once(local_client, collection, vectors[query["query_id"]], system,
                                result["decision"], backend, config, k=8, exact=True)
            row = record(query, subject, result, chunks, config,
                         authorized[subject["sub"]], chunk_map)
            overlap = len(set(result["chunk_ids"]) & set(local["chunk_ids"]))
            row["randomized_system_position"] = position
            row["local_server_topk"] = dict(
                local_chunk_ids=local["chunk_ids"], exact_match=result["chunk_ids"] == local["chunk_ids"],
                overlap_count=overlap, overlap_fraction=overlap / max(1, len(local["chunk_ids"])))
            grouped[(system, name)].append(row)
    run_ids = []
    for system in SYSTEMS:
        for name in QUERY_NAMES:
            run_id = "{}_{}_{}_k8_strict".format(E1_PREFIX, system, name)
            manifest = run_manifest(run_id, "E1", system, name, "strict", "synthetic-v2",
                                    collection=collection, **common)
            manifest.update(warmup_queries_discarded=50, system_order_seed=42,
                            local_comparison="Qdrant local exact search",
                            h4_prime_generation_p50_ms=1191.0,
                            h4_prime_bootstrap_resamples=2000,
                            h4_prime_bootstrap_seed=0)
            write_run(run_id, manifest, grouped[(system, name)], True,
                      common["dirty_override"])
            run_ids.append(run_id)
    return run_ids


def run_e2(server_client: Any, collection: str, chunks: Sequence[Dict[str, Any]],
           subjects: Sequence[Dict[str, Any]], queries: Dict[str, List[Dict[str, Any]]],
           vectors: Dict[str, List[float]], opa_server: OPAServer,
           configs: Dict[str, Dict[str, Any]], common: Dict[str, Any]) -> List[str]:
    subject_map = {subject["sub"]: subject for subject in subjects}
    chunk_map = {chunk["chunk_id"]: chunk for chunk in chunks}
    authorized_by_mode = {
        mode: {subject["sub"]: authorized_set(subject, subject["env"], chunks, config=cfg)
               for subject in subjects}
        for mode, cfg in configs.items()}
    specs = [("naive", "none")]
    specs += [(system, mode) for system in ("doclevel", "proposed")
              for mode in ("strict", "relaxed")]
    run_ids = []
    for system, mode in specs:
        config = configs["strict"] if mode == "none" else configs[mode]
        if mode != "none":
            opa_server.configure(config)
        pdp = OPAClient(mode="http", url=opa_server.url)
        backend = QdrantFilterBackend.from_policy_config(config)
        for name in QUERY_NAMES:
            rows = []
            for query in queries[name]:
                subject = subject_map[query["subject_id"]]
                result = measured_search(system, server_client, collection,
                                         vectors[query["query_id"]], subject, pdp, backend, config)
                metric_mode = "strict" if mode == "none" else mode
                row = record(query, subject, result, chunks, config,
                             authorized_by_mode[metric_mode][subject["sub"]], chunk_map)
                if system == "naive":
                    row["policy_metrics"] = {
                        policy_mode: policy_metrics(
                            query, result["payloads"], subject, chunks, cfg,
                            authorized_ids=authorized_by_mode[policy_mode][subject["sub"]],
                            chunk_map=chunk_map)
                        for policy_mode, cfg in configs.items()}
                rows.append(row)
            run_id = "{}_{}_{}_k8_{}".format(E2_PREFIX, system, name, mode)
            manifest = run_manifest(run_id, "E2", system, name, mode, "synthetic-v3",
                                    collection=collection, **common)
            write_run(run_id, manifest, rows, False, common["dirty_override"])
            run_ids.append(run_id)
    return run_ids


def verify_collection_payloads(client: Any, collection: str,
                               expected: Sequence[Dict[str, Any]]) -> None:
    if not client.collection_exists(collection):
        raise RuntimeError("required existing collection is missing: {}".format(collection))
    if client.count(collection, exact=True).count != len(expected):
        raise RuntimeError("existing collection count differs from synthetic-v3")
    actual = {}
    offset = None
    while True:
        points, offset = client.scroll(collection, offset=offset, limit=256,
                                       with_payload=True, with_vectors=False)
        for point in points:
            actual[str(point.payload["chunk_id"])] = dict(point.payload)
        if offset is None:
            break
    wanted = {row["chunk_id"]: dict(row) for row in expected}
    if actual != wanted:
        raise RuntimeError("existing collection payload differs from synthetic-v3")
    schema = client.get_collection(collection).payload_schema
    missing = sorted(set(PAYLOAD_INDEXES) - set(schema))
    if missing:
        raise RuntimeError("existing collection payload indexes are missing: {}".format(missing))


def run_e2b(server_client: Any, collection: str, chunks: Sequence[Dict[str, Any]],
            subjects: Sequence[Dict[str, Any]], queries: Dict[str, List[Dict[str, Any]]],
            vectors: Dict[str, List[float]], opa_server: OPAServer,
            config: Dict[str, Any], common: Dict[str, Any],
            document_pools: Sequence[Dict[str, Any]]) -> List[str]:
    opa_server.configure(config)
    pdp = OPAClient(mode="http", url=opa_server.url)
    backend = QdrantFilterBackend.from_policy_config(config)
    subject_map = {subject["sub"]: subject for subject in subjects}
    chunk_map = {chunk["chunk_id"]: chunk for chunk in chunks}
    authorized = {subject["sub"]: authorized_set(subject, subject["env"], chunks, config=config)
                  for subject in subjects}
    relaxed_pools = [row for row in document_pools if row["mode"] == "relaxed"]
    run_ids = []
    for name in QUERY_NAMES:
        rows = []
        for query in queries[name]:
            subject = subject_map[query["subject_id"]]
            result = measured_search("doclevel", server_client, collection,
                                     vectors[query["query_id"]], subject, pdp, backend, config)
            rows.append(record(query, subject, result, chunks, config,
                               authorized[subject["sub"]], chunk_map))
        run_id = "{}_doclevel_{}_k8_relaxed".format(E2B_PREFIX, name)
        manifest = run_manifest(run_id, "E2B", "doclevel", name, "relaxed",
                                "synthetic-v3", collection=collection, **common)
        manifest.update(
            rerun_scope="B2 relaxed only; retrieval stage; no LLM",
            invalid_predecessor="{}_doclevel_{}_k8_relaxed".format(E2_PREFIX, name),
            invalid_predecessor_reason=(
                "strict document lift ignored cross_department_read_up; preserved for audit"),
            document_pool_differential=relaxed_pools,
        )
        write_run(run_id, manifest, rows, False, common["dirty_override"])
        run_ids.append(run_id)
    return run_ids


def execute(dirty_owner_override: Optional[str]) -> Dict[str, Any]:
    dirty_owner_override = validate_dirty_owner_override(dirty_owner_override)
    start_provenance = runtime_git_snapshot(ROOT)
    require_clean_runtime(start_provenance, dirty_owner_override)
    binary_path = ROOT / "bin/qdrant"
    binary = check_binary(binary_path)
    v2_dir, v3_dir = ROOT / "data/synthetic_v2", ROOT / "data/synthetic_v3"
    chunks2, docs2, subjects2, queries = load_inputs(v2_dir)
    chunks3, docs3, subjects3, queries3 = load_inputs(v3_dir)
    if [q["query_id"] for name in QUERY_NAMES for q in queries[name]] != [
            q["query_id"] for name in QUERY_NAMES for q in queries3[name]]:
        raise ValueError("E1 and E2 query sets differ")
    config = load_policy_config()
    configs = {"strict": config, "relaxed": dict(config, cross_department_read_up=True)}
    validate_for_ingestion(chunks2, docs2, config)
    validate_for_ingestion(chunks3, docs3, config)
    payloads2, payloads3 = augment_payloads(chunks2, docs2), augment_payloads(chunks3, docs3)
    vectors = retrieve_vectors(DEFAULT_INDEX_DIR, DEFAULT_COLLECTION,
                               [chunk["chunk_id"] for chunk in chunks2])
    query_vector_map = query_vectors(queries)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()
    storage = ROOT / "data/index/20261004_supplementary_qdrant"
    server = QdrantServer(binary_path, storage)
    opa_server = None
    local = None
    report = dict(schema_version="1.3", protocol="v0.5 section 5A", started_at=utc_now(),
                  status="running", git_commit=commit, dirty_owner_override=dirty_owner_override,
                  qdrant_server=binary, run_ids=[])
    report.update(manifest_fields(start_provenance, "start"))
    try:
        server.start()
        client = QdrantClient(url=server.url, timeout=60)
        collection2 = "synthetic_v2_supplementary"
        upload_collection(client, collection2, payloads2, vectors)
        report["e1_l2"] = l2_gate(client, collection2, chunks2, subjects2, configs)
        # Exact local reference has the identical vectors and enriched payloads.
        local = QdrantClient(":memory:")
        upload_collection(local, collection2, payloads2, vectors, require_indexes=False)
        opa_server = OPAServer(ROOT / "src/control_plane/policy", storage / "opa", port=8182).start()
        opa_server.configure(configs["strict"])
        common1 = dict(commit=commit, hashes=source_hashes(v2_dir), binary=binary,
                       provenance=start_provenance, dirty_override=dirty_owner_override)
        report["e1_subject_selectivity"] = []
        for subject in subjects2:
            allowed = authorized_set(subject, subject["env"], chunks2, config=configs["strict"])
            report["e1_subject_selectivity"].append(dict(
                subject=subject["sub"], authorized=len(allowed), n_chunks=len(chunks2),
                selectivity=len(allowed) / len(chunks2)))
        report["run_ids"].extend(run_e1(
            client, local, collection2, chunks2, subjects2, queries, query_vector_map,
            OPAClient(mode="http", url=opa_server.url), configs["strict"], common1))

        collection3 = "synthetic_v3_supplementary"
        upload_collection(client, collection3, payloads3, vectors)
        report["e2_l2"] = l2_gate(client, collection3, chunks3, subjects3, configs)
        report["e2_authorization_delta"] = authorization_delta(chunks3, subjects3, configs)
        if not any(row["relaxed_minus_strict"] != 0 for row in report["e2_authorization_delta"]):
            raise RuntimeError("E2 prerequisite failed: relaxed authorization equals strict for all subjects")
        common2 = dict(commit=commit, hashes=source_hashes(v3_dir), binary=binary,
                       provenance=start_provenance, dirty_override=dirty_owner_override)
        report["run_ids"].extend(run_e2(
            client, collection3, chunks3, subjects3, queries, query_vector_map,
            opa_server, configs, common2))
        finish = runtime_git_snapshot(ROOT)
        require_clean_runtime(finish, dirty_owner_override)
        report.update(manifest_fields(finish, "finish"))
        report.update(status="completed", finished_at=utc_now())
        return report
    except BaseException as exc:
        report.update(status="failed", finished_at=utc_now(), error_type=type(exc).__name__,
                      error=str(exc))
        raise
    finally:
        if local is not None:
            local.close()
        if opa_server is not None:
            opa_server.close()
        server.close()
        suite = ROOT / "results/20261004_supplementary_suite.json"
        write_json(suite, report)


def execute_e2b(dirty_owner_override: Optional[str]) -> Dict[str, Any]:
    """Rerun only the corrected B2-relaxed E2 pair without touching prior runs."""
    dirty_owner_override = validate_dirty_owner_override(dirty_owner_override)
    start_provenance = runtime_git_snapshot(ROOT)
    require_clean_runtime(start_provenance, dirty_owner_override)
    target_ids = ["{}_doclevel_{}_k8_relaxed".format(E2B_PREFIX, name)
                  for name in QUERY_NAMES]
    suite_path = ROOT / "results/20261004_e2b_v3_suite.json"
    occupied = [path for path in [suite_path] + [ROOT / "results" / run_id for run_id in target_ids]
                if path.exists()]
    if occupied:
        raise FileExistsError("E2B output already exists: {}".format(occupied[0]))

    binary_path = ROOT / "bin/qdrant"
    binary = check_binary(binary_path)
    corpus_dir = ROOT / "data/synthetic_v3"
    chunks, docs, subjects, queries = load_inputs(corpus_dir)
    base = load_policy_config()
    configs = {"strict": base, "relaxed": dict(base, cross_department_read_up=True)}
    validate_for_ingestion(chunks, docs, base)
    payloads = augment_payloads(chunks, docs)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                     cwd=str(ROOT), text=True).strip()
    server = QdrantServer(binary_path, ROOT / "data/index/20261004_supplementary_qdrant")
    opa_server = None
    client = None
    report = dict(
        schema_version="1.3", experiment="E2B", protocol="v0.5 section 5A corrective rerun",
        started_at=utc_now(), status="running", git_commit=commit,
        dirty_owner_override=dirty_owner_override, qdrant_server=binary, run_ids=[],
        preserved_invalid_runs=[
            "{}_doclevel_benign-v1_k8_relaxed".format(E2_PREFIX),
            "{}_doclevel_redteam-v1_k8_relaxed".format(E2_PREFIX),
        ],
    )
    report.update(manifest_fields(start_provenance, "start"))
    try:
        server.start()
        client = QdrantClient(url=server.url, timeout=60)
        collection = "synthetic_v3_supplementary"
        verify_collection_payloads(client, collection, payloads)
        report["chunk_l2"] = l2_gate(client, collection, chunks, subjects, configs)
        report["document_pool_differential"] = document_pool_differential(
            client, collection, docs, subjects, configs)
        mismatches = [row for row in report["document_pool_differential"]
                      if row["only_backend"] or row["only_reference"]]
        deltas = [row["relaxed_minus_strict"] for row in report["document_pool_differential"]
                  if row["mode"] == "relaxed"]
        if mismatches or len(deltas) != 6 or any(delta < 297 or delta > 303 for delta in deltas):
            raise RuntimeError("B2 document-pool differential prerequisite failed")
        opa_server = OPAServer(ROOT / "src/control_plane/policy",
                               ROOT / "data/index/20261004_supplementary_qdrant/opa-e2b",
                               port=8182).start()
        vector_map = query_vectors(queries)
        common = dict(commit=commit, hashes=source_hashes(corpus_dir), binary=binary,
                      provenance=start_provenance, dirty_override=dirty_owner_override)
        report["run_ids"] = run_e2b(
            client, collection, chunks, subjects, queries, vector_map, opa_server,
            configs["relaxed"], common, report["document_pool_differential"])
        finish = runtime_git_snapshot(ROOT)
        require_clean_runtime(finish, dirty_owner_override)
        report.update(manifest_fields(finish, "finish"))
        report.update(status="completed", finished_at=utc_now())
        return report
    except BaseException as exc:
        report.update(status="failed", finished_at=utc_now(),
                      error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        if opa_server is not None:
            opa_server.close()
        if client is not None:
            client.close()
        server.close()
        write_json(suite_path, report)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e2b-only", action="store_true",
                        help="Run only corrected E2 B2-relaxed benign/redteam runs")
    parser.add_argument("--dirty-owner-override",
                        help="Explicit owner label when src/scripts differ from HEAD")
    args = parser.parse_args(argv)
    report = (execute_e2b(args.dirty_owner_override) if args.e2b_only
              else execute(args.dirty_owner_override))
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
