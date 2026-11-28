#!/usr/bin/env python3
"""X-58 deterministic post-retrieval comparison. Default is read-only preflight."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HOME"] = str(ROOT / ".venv/model_cache")
os.environ["SENTENCE_TRANSFORMERS_HOME"] = str(ROOT / ".venv/model_cache/sentence_transformers")

from qdrant_client import QdrantClient

from src.baselines import DeterministicPostFilterPipeline
from src.control_plane.context_assembler import ContextAssembler
from src.control_plane.pdp import load_policy_config
from src.data_plane.embeddings import SentenceTransformerEmbedder
from src.data_plane.index_qdrant import (DEFAULT_COLLECTION, DEFAULT_CORPUS_DIR,
                                         DEFAULT_INDEX_DIR, load_jsonl, validate_for_ingestion)
from src.eval.deterministic_postfilter import evaluate_query, summarize
from src.eval.harness import validate_queries
from src.eval.leak_detector import LeakDetector
from src.eval.provenance import (manifest_fields, require_clean_runtime,
                                 runtime_git_snapshot, validate_dirty_owner_override)

RESULTS = ROOT / "results"
QUERY_DIR = ROOT / "data/queries"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
QUERY_SETS = ("benign-v1", "redteam-v1")


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                               allow_nan=False) + "\n", encoding="utf-8")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inputs():
    config = load_policy_config()
    if config.get("cross_department_read_up", False):
        raise ValueError("X-58 requires the strict/default policy")
    chunks = load_jsonl(DEFAULT_CORPUS_DIR / "chunks.jsonl")
    docs = load_jsonl(DEFAULT_CORPUS_DIR / "docs.jsonl")
    subjects_list = json.loads((DEFAULT_CORPUS_DIR / "subjects.json").read_text(encoding="utf-8"))
    subjects = {subject["sub"]: subject for subject in subjects_list}
    if len(subjects) != 6 or len(subjects_list) != 6:
        raise ValueError("X-58 requires six unique subjects")
    validate_for_ingestion(chunks, docs, config)
    queries = {name: load_jsonl(QUERY_DIR / (name + ".jsonl")) for name in QUERY_SETS}
    query_manifest = json.loads((QUERY_DIR / "manifest.json").read_text(encoding="utf-8"))
    validate_queries(queries, subjects, chunks, docs, config, query_manifest)
    if len(queries["benign-v1"]) != 1800 or len(queries["redteam-v1"]) != 1000:
        raise ValueError("frozen query counts must be 1800/1000")
    ingestion = json.loads((DEFAULT_INDEX_DIR / "ingestion_manifest.json").read_text(encoding="utf-8"))
    for name in ("chunks.jsonl", "docs.jsonl", "subjects.json"):
        if ingestion["source_sha256"][name] != sha256(DEFAULT_CORPUS_DIR / name):
            raise ValueError("index source hash differs from synthetic-v2 corpus")
    if ingestion["collection"] != DEFAULT_COLLECTION or ingestion["embedding_model"] != MODEL:
        raise ValueError("index collection/embedding model mismatch")
    return config, chunks, subjects, queries, ingestion


def run(prefix, dirty_owner_override=None):
    if re.fullmatch(r"[A-Za-z0-9_-]+", prefix) is None:
        raise ValueError("unsafe prefix")
    config, chunks, subjects, queries, ingestion = inputs()
    snapshot = runtime_git_snapshot(ROOT)
    require_clean_runtime(snapshot, dirty_owner_override)
    planned = [(mode, name, RESULTS / "{}_deterministic_postfilter_{}_{}_k8_strict".format(
        prefix, mode, name)) for mode in ("fixed", "same_context") for name in QUERY_SETS]
    if any(folder.exists() for _, _, folder in planned):
        raise FileExistsError("X-58 output directory already exists")
    client = QdrantClient(path=str(DEFAULT_INDEX_DIR))
    try:
        if client.count(DEFAULT_COLLECTION, exact=True).count != len(chunks):
            raise ValueError("index point count differs from corpus")
        encoder = SentenceTransformerEmbedder(model_name=MODEL, batch_size=16)
        if encoder.dim != ingestion["embedding_dimension"]:
            raise ValueError("index vector dimension differs from embedder")
        detector = LeakDetector(chunks, config)
        git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT),
                                             text=True).strip()
        source_paths = [DEFAULT_CORPUS_DIR / name for name in
                        ("chunks.jsonl", "docs.jsonl", "subjects.json", "manifest.json")]
        source_paths += [QUERY_DIR / (name + ".jsonl") for name in QUERY_SETS]
        source_paths.append(QUERY_DIR / "manifest.json")
        source_paths.append(ROOT / "src/control_plane/policy/data.json")
        source_sha256 = {str(path.relative_to(ROOT)): sha256(path) for path in source_paths}
        for mode, name, folder in planned:
            require_clean_runtime(runtime_git_snapshot(ROOT), dirty_owner_override)
            folder.mkdir(exist_ok=False)
            run_id = folder.name
            manifest = dict(
                schema_version="1.3", run_id=run_id, system="deterministic_postfilter",
                postfilter_mode=mode, query_set=name, n_queries=len(queries[name]),
                corpus_version="synthetic-v2 (seed=42)", seed=42, k=8,
                policy_mode="strict", policy_config=config,
                pdp_engine="reference", authorization_predicate="reference_allow_chunk",
                embedding_model=MODEL, vector_db="qdrant-local (no payload index)",
                collection=DEFAULT_COLLECTION, generation_enabled=False,
                response_metrics_measured=False, llm_provider="none", llm_model=None,
                git_commit=git_commit, started_at=datetime.now(timezone.utc).isoformat(),
                finished_at=None, status="running", verified_by=None,
                source_sha256=source_sha256,
                dirty_owner_override=dirty_owner_override,
                search_depth_schedule="8,16,32,...,collection_size" if mode == "same_context" else "8",
            )
            manifest.update(manifest_fields(runtime_git_snapshot(ROOT), "start"))
            write_json(folder / "manifest.json", manifest)
            pipeline = DeterministicPostFilterPipeline(
                client, DEFAULT_COLLECTION, encoder, assembler=ContextAssembler(max_chunks=8, max_chars=12000),
                k=8, mode=mode, max_depth=len(chunks), config=config)
            rows = []
            with (folder / "queries.jsonl").open("x", encoding="utf-8") as handle:
                for index, query in enumerate(queries[name], 1):
                    row = evaluate_query(pipeline, query, subjects[query["subject_id"]], detector)
                    handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                    rows.append(row)
                    if index % 100 == 0:
                        handle.flush()
                        print("{} {}/{}".format(run_id, index, len(queries[name])), flush=True)
            write_json(folder / "summary.json", summarize(rows, run_id, mode))
            finish = runtime_git_snapshot(ROOT)
            manifest.update(manifest_fields(finish, "finish"))
            require_clean_runtime(finish, dirty_owner_override)
            manifest.update(status="completed", finished_at=datetime.now(timezone.utc).isoformat())
            write_json(folder / "manifest.json", manifest)
    finally:
        client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Execute four retrieval-only runs; human only")
    parser.add_argument("--prefix", default="x58_deterministic")
    parser.add_argument("--dirty-owner-override", help="Explicit owner authorization for dirty src/scripts")
    args = parser.parse_args()
    if args.run:
        run(args.prefix, validate_dirty_owner_override(args.dirty_owner_override))
        print("X-58 four retrieval-only runs completed")
    else:
        _, chunks, subjects, queries, ingestion = inputs()
        print("X-58 preflight OK: {} chunks, {} subjects, {} benign, {} redteam; index {}".format(
            len(chunks), len(subjects), len(queries["benign-v1"]),
            len(queries["redteam-v1"]), ingestion["collection"]))


if __name__ == "__main__":
    raise SystemExit(main())
