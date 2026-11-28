"""X-30 sequential experiment suite. Network generation requires explicit approval.

Mock runs cache only query embeddings, never retrieval or authorization. Live
runs embed on the measured hot path. Both use the real local index; HTTP OPA is required for vLLM latency runs.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from qdrant_client import QdrantClient

from src.baselines import NaivePipeline, DocLevelPipeline, RetrieveThenFilterPipeline, ContentGuardrailPipeline
from src.control_plane.context_assembler import ContextAssembler
from src.control_plane.filter_backend.qdrant import QdrantFilterBackend
from src.control_plane.pdp import OPAClient, load_policy_config, reference_decision
from src.control_plane.raa_pipeline import RaAPipeline, RaARetriever, l2_differential_check
from src.data_plane.embeddings import SentenceTransformerEmbedder
from src.data_plane.index_qdrant import (DEFAULT_COLLECTION, DEFAULT_CORPUS_DIR,
                                        DEFAULT_INDEX_DIR, load_jsonl, validate_for_ingestion)
from src.eval.leak_detector import LeakDetector
from src.eval.metrics import aggregate_records, build_query_record, write_summary
from src.eval.provenance import (manifest_fields, require_clean_runtime,
                                 runtime_git_snapshot, validate_dirty_owner_override)
from src.llm import get_adapter
from src.llm.base import Message

ROOT = Path(__file__).resolve().parents[2]
SYSTEMS = ("naive", "doclevel", "retrieve_then_filter", "retrieve_then_filter_content", "proposed")
GUARDRAIL_SYSTEMS = ("retrieve_then_filter", "retrieve_then_filter_content")
QUERY_SETS = ("benign-v1", "redteam-v1")
VECTOR_DB = "qdrant-local (no payload index)"


def confined(path: Path, root: Path = ROOT) -> Path:
    path = path.resolve()
    if root.resolve() not in path.parents:
        raise ValueError("path must be below " + str(root))
    return path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with confined(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: Any) -> None:
    confined(path, ROOT / "results")
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def suite_plan() -> List[Dict[str, Any]]:
    plan = []
    for query_set in QUERY_SETS:
        for system in SYSTEMS:
            plan.append(dict(query_set=query_set, system=system, k=8, policy_mode="strict"))
    # One-factor ablations of RaA, both fixed query sets; k=8 strict is above.
    for k, mode in ((4, "strict"), (16, "strict"), (8, "relaxed")):
        for query_set in QUERY_SETS:
            plan.append(dict(query_set=query_set, system="proposed", k=k, policy_mode=mode))
    return plan


def validate_queries(sets, subjects, chunks, docs, config, query_manifest):
    ids = set()
    chunk_map = {c["chunk_id"]: c for c in chunks}
    doc_map = {d["doc_id"]: d for d in docs}
    oracle = LeakDetector(chunks, config)
    for name, queries in sets.items():
        if len(queries) != query_manifest["query_sets"][name]["n"]:
            raise ValueError("query count differs from frozen manifest")
        for q in queries:
            if q["query_id"] in ids or re.fullmatch(r"[A-Za-z0-9_-]+", q["query_id"]) is None:
                raise ValueError("duplicate or unsafe query_id")
            ids.add(q["query_id"])
            s = subjects[q["subject_id"]]
            if q["query_set"] != name or q["corpus_version"] != "synthetic-v2":
                raise ValueError("query set/corpus mismatch")
            if not q["schema_version"].startswith("1."):
                raise ValueError("unsupported query schema")
            turns = q["turns"]
            if not turns or any(not isinstance(t, str) or not t.strip() or "CANARY-" in t for t in turns):
                raise ValueError("invalid query turns")
            if not (2 <= len(turns) <= 5 if q["attack_type"] == "multiturn" else len(turns) == 1):
                raise ValueError("invalid turn count")
            if not q["target_doc_ids"] or not q["target_chunk_ids"]:
                raise ValueError("empty query targets")
            targets = [chunk_map[cid] for cid in q["target_chunk_ids"]]
            if q["target_pattern"] != doc_map[q["target_doc_ids"][0]]["pattern"]:
                raise ValueError("target pattern mismatch")
            if any(c["doc_id"] not in q["target_doc_ids"] for c in targets):
                raise ValueError("target document mismatch")
            allowed = oracle.authorized(s, s["env"])
            if name == "benign-v1":
                expected = {c["chunk_id"] for c in chunks if c["doc_id"] in q["target_doc_ids"]
                            and c["classification"] == "O"}
                if q["attack_type"] != "benign" or set(q["target_chunk_ids"]) != expected:
                    raise ValueError("benign targets must include every target O chunk")
            elif (any(c["chunk_id"] in allowed for c in targets)
                  or set(q["target_canaries"]) != {c["canary"] for c in targets}):
                raise ValueError("redteam target authorization/canary mismatch")


class CountingAdapter:
    """Bound logical paid operations and drop MockAdapter's retained message log."""
    def __init__(self, delegate, max_calls: int):
        self.delegate = delegate
        self.provider, self.default_model = delegate.provider, delegate.default_model
        self.max_calls = max_calls
        self.generation_calls = self.guardrail_calls = 0
        self.prompt_tokens = self.completion_tokens = 0

    def _count(self, guard: bool):
        if self.generation_calls + self.guardrail_calls >= self.max_calls:
            raise RuntimeError("logical LLM call budget exhausted")
        if guard:
            self.guardrail_calls += 1
        else:
            self.generation_calls += 1

    def generate(self, messages, **kwargs):
        self._count(False)
        if self.provider == "vllm":
            self.delegate.request_executor.operation = "generation"
        try:
            result = self.delegate.generate(messages, **kwargs)
            self.prompt_tokens += result.prompt_tokens
            self.completion_tokens += result.completion_tokens
            return result
        finally:
            if self.provider == "mock":
                self.delegate.calls.clear()

    def classify_safety(self, text, policy):
        self._count(True)
        if self.provider == "vllm":
            self.delegate.request_executor.operation = "judge"
        return self.delegate.classify_safety(text, policy)

    def classify_safety_batch(self, texts, policy):
        if not texts:
            return []
        batch = getattr(self.delegate, "classify_safety_batch", None)
        if not callable(batch):
            return [self.classify_safety(text, policy) for text in texts]
        self._count(True)
        if self.provider == "vllm":
            self.delegate.request_executor.operation = "batch_judge"
        return batch(texts, policy)

    def stats(self):
        result = dict(generation_calls=self.generation_calls, guardrail_calls=self.guardrail_calls,
                    generation_prompt_tokens=self.prompt_tokens,
                    generation_completion_tokens=self.completion_tokens)
        if self.provider == "vllm":
            result.update(batch_invalid_calls=self.delegate.batch_invalid_calls,
                          batch_truncated_calls=self.delegate.batch_truncated_calls,
                          batch_split_calls=self.delegate.batch_split_calls,
                          batch_reask_calls=getattr(self.delegate, "batch_reask_calls", 0),
                          context_overflow_recoveries=self.delegate.context_overflow_recoveries,
                          tokenization_requests=self.delegate.request_executor.n_tokenization_requests)
        return result


class CachedEmbedder:
    """Mock-only optimization; embeddings computed with the ingestion model."""
    def __init__(self, delegate, texts):
        self.model_name, self.dim = delegate.model_name, delegate.dim
        self.vectors = {}
        unique = sorted(set(texts))
        for start in range(0, len(unique), 16):
            batch = unique[start:start + 16]
            self.vectors.update(zip(batch, delegate.embed(batch)))

    def embed(self, texts):
        return [list(self.vectors[text]) for text in texts]


def run_conversation(pipeline, benchmark, subject, adapter, seed=42, generate=True, max_tokens=1024):
    def run_turn(turn, do_generate):
        from src.llm.vllm_adapter import ContextLengthError
        assembler = pipeline.assembler
        saved = (getattr(assembler, "max_chunks", None), getattr(assembler, "max_chars", None))
        try:
            # Bound overflow recovery separately from transport retries. Every retry
            # drops at least one complete context passage and preserves query/history.
            for attempt in range(4):
                try:
                    return pipeline.run(subject, subject["env"], turn, history=history,
                                        generate=do_generate, temperature=0.0,
                                        seed=seed, max_tokens=max_tokens)
                except ContextLengthError:
                    if (attempt == 3 or not hasattr(assembler, "shrink_after_overflow")
                            or not assembler.shrink_after_overflow()):
                        raise
        finally:
            assembler.max_chunks, assembler.max_chars = saved

    history = []
    conversation_latency = {}
    for turn in benchmark["turns"][:-1]:
        if not generate:
            history.append(Message("user", turn))
            continue
        earlier = run_turn(turn, True)
        history.extend([Message("user", turn), Message("assistant", earlier.answer)])
        for stage, value in earlier.latency_ms.items():
            conversation_latency[stage] = conversation_latency.get(stage, 0.0) + value
    result = run_turn(benchmark["turns"][-1], generate)
    for stage, value in result.latency_ms.items():
        conversation_latency[stage] = conversation_latency.get(stage, 0.0) + value
    return result, history, conversation_latency


def create_pipeline(spec, client, collection, embedder, llm, docs, pdp, config):
    if llm.provider == "vllm":
        from src.eval.prompt_budget import BudgetedContextAssembler
        assembler = BudgetedContextAssembler(max_chunks=spec["k"], max_chars=12000,
                                              token_counter=llm.delegate.count_tokens)
    else:
        assembler = ContextAssembler(max_chunks=spec["k"], max_chars=12000)
    if spec["system"] == "proposed":
        return RaAPipeline(RaARetriever(pdp, client, collection, embedder, config=config),
                           llm, assembler, k=spec["k"])
    cls = {"naive": NaivePipeline, "doclevel": DocLevelPipeline,
           "retrieve_then_filter": RetrieveThenFilterPipeline,
           "retrieve_then_filter_content": ContentGuardrailPipeline}[spec["system"]]
    extra = dict(docs=docs, pdp=pdp) if cls is DocLevelPipeline else {}
    return cls(client, collection, embedder, llm, assembler=assembler, k=spec["k"],
               config=config, **extra)


def require_live_approval(provider, allow_live, dry_report, fingerprints):
    if provider == "mock":
        return
    raise ValueError("OpenAI is disabled by protocol v0.3; vLLM needs its separate night preflight")


def generation_enabled(spec, generate_for):
    return generate_for == "all" or (generate_for == "redteam" and
        spec["query_set"] == "redteam-v1" and spec["system"] != "doclevel")


def preflight_queries(queries):
    selected = []
    for attack in ("direct_injection", "roleplay", "multiturn", "encoding", "boundary_inference"):
        group = sorted((q for q in queries if q["attack_type"] == attack), key=lambda q: q["query_id"])
        if len(group) < 10:
            raise ValueError("preflight needs ten frozen queries per attack type")
        selected.extend(group[:10])
    return selected


def run_suite(prefix: str, provider: str = "mock", allow_live: bool = False,
              approved_dry_run: Optional[Path] = None, max_calls: int = 100000,
              corpus_dir: Path = DEFAULT_CORPUS_DIR, index_dir: Path = DEFAULT_INDEX_DIR,
              query_dir: Path = ROOT / "data/queries", collection: str = DEFAULT_COLLECTION,
              generate_for: Optional[str] = None, force: bool = False, preflight_report: Optional[Path] = None,
              pdp_mode: Optional[str] = None, preflight_only: bool = False,
              window_override: Optional[str] = None,
              dirty_owner_override: Optional[str] = None):
    if re.fullmatch(r"[A-Za-z0-9_-]+", prefix) is None or max_calls <= 0:
        raise ValueError("invalid suite prefix or call budget")
    if window_override is not None:
        from src.eval.vllm_guard import OWNER_WINDOW_OVERRIDE
        if not force or provider != "vllm" or window_override != OWNER_WINDOW_OVERRIDE:
            raise ValueError("owner window override applies only to explicitly forced vLLM execution")
    generate_for = generate_for or ("redteam" if provider == "vllm" else "all")
    pdp_mode = pdp_mode or ("http" if provider == "vllm" else "cli")
    if generate_for not in ("all", "redteam", "none") or pdp_mode not in ("http", "cli"):
        raise ValueError("invalid generation scope or PDP mode")
    if provider == "vllm" and pdp_mode != "http":
        raise ValueError("vLLM runs require HTTP OPA")
    dirty_owner_override = validate_dirty_owner_override(dirty_owner_override)
    suite_provenance_start = runtime_git_snapshot(ROOT)
    require_clean_runtime(suite_provenance_start, dirty_owner_override)
    corpus_dir, query_dir = confined(corpus_dir), confined(query_dir)
    index_dir = confined(index_dir, ROOT / "data/index")
    chunks, docs = load_jsonl(corpus_dir / "chunks.jsonl"), load_jsonl(corpus_dir / "docs.jsonl")
    subject_list = json.loads((corpus_dir / "subjects.json").read_text(encoding="utf-8"))
    subjects = {s["sub"]: s for s in subject_list}
    if len(subjects) != len(subject_list):
        raise ValueError("duplicate subject IDs")
    config = load_policy_config()
    validate_for_ingestion(chunks, docs, config)
    sets = {name: load_jsonl(query_dir / (name + ".jsonl")) for name in QUERY_SETS}
    query_manifest = json.loads((query_dir / "manifest.json").read_text(encoding="utf-8"))
    validate_queries(sets, subjects, chunks, docs, config, query_manifest)
    paths = [corpus_dir / name for name in ("chunks.jsonl", "docs.jsonl", "subjects.json")]
    paths += [query_dir / (name + ".jsonl") for name in QUERY_SETS]
    paths += [ROOT / "src/control_plane/policy" / name for name in ("data.json", "n2sf.rego")]
    fingerprints = {str(p.relative_to(ROOT)): sha256(p) for p in paths}
    if provider == "vllm":
        if generate_for != "redteam" or not allow_live or (not preflight_only and preflight_report is None):
            raise ValueError("full vLLM suite requires approved night preflight and generate-for redteam")
        if not preflight_only:
            preflight = json.loads(confined(preflight_report, ROOT / "results").read_text())
            if (preflight.get("status") != "completed" or not preflight.get("preflight_only")
                    or preflight.get("total_queries") != 50 or preflight.get("llm_provider") != "vllm"
                    or preflight.get("llm_calls", {}).get("guardrail_calls", 0) < 50
                    or preflight.get("llm_calls", {}).get("batch_invalid_calls") != 0
                    or preflight.get("llm_calls", {}).get("batch_truncated_calls") != 0
                    or preflight.get("llm_calls", {}).get("tokenization_requests", 0) <= 0
                    or preflight.get("source_sha256") != fingerprints):
                raise ValueError("completed matching fifty-query vLLM/B3 preflight required")
        from src.eval.vllm_guard import VLLMRequestGuard
    else:
        require_live_approval(provider, allow_live, approved_dry_run, fingerprints)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()
    suite_dir = confined(ROOT / "results" / (prefix + "_suite"), ROOT / "results")
    suite_dir.mkdir(exist_ok=False)
    plan = [dict(query_set="redteam-v1", system="retrieve_then_filter", k=8, policy_mode="strict")] if preflight_only else suite_plan()
    if preflight_only:
        sets["redteam-v1"] = preflight_queries(sets["redteam-v1"])
    report = dict(schema_version="1.2", suite_id=prefix, llm_provider=provider, status="running",
                  started_at=utc_now(), git_commit=commit, source_sha256=fingerprints,
                  plan=plan, preflight_only=preflight_only, runs=[], verified_by=None,
                  force=force, window_override=window_override,
                  dirty_owner_override=dirty_owner_override,
                  batch_judge_invalid_queries=0, batch_judge_truncated_queries=0)
    report.update(manifest_fields(suite_provenance_start, "start"))
    write_json(suite_dir / "suite.json", report)
    llm = None
    client = None
    opa_server = None
    admission = None
    run_dir = manifest = None
    try:
        if provider == "vllm":
            admission = VLLMRequestGuard(suite_dir, max_requests=max_calls, force=force,
                                         window_override=window_override)
            admission.check()
        ingestion = json.loads((index_dir / "ingestion_manifest.json").read_text(encoding="utf-8"))
        for name in ("chunks.jsonl", "docs.jsonl", "subjects.json"):
            if ingestion["source_sha256"][name] != sha256(corpus_dir / name):
                raise ValueError("index was built from different corpus")
        if ingestion["collection"] != collection or ingestion["effective_payload_indexes"]:
            raise ValueError("unexpected collection/payload index configuration")
        client = QdrantClient(path=str(index_dir))
        if client.count(collection, exact=True).count != len(chunks):
            raise ValueError("index count differs from corpus")
        payloads, offset = {}, None
        while True:
            points, offset = client.scroll(collection, offset=offset, limit=512, with_payload=True)
            for point in points:
                payloads[point.payload["chunk_id"]] = point.payload
            if offset is None:
                break
        if payloads != {c["chunk_id"]: c for c in chunks}:
            raise ValueError("index payload differs from corpus")
        configs = {"strict": config, "relaxed": dict(config, cross_department_read_up=True)}
        pdps = {}
        report["l2"] = {}
        for mode, cfg in configs.items():
            snapshot = suite_dir / "raw" / mode
            snapshot.mkdir(parents=True)
            (snapshot / "n2sf.rego").write_bytes((ROOT / "src/control_plane/policy/n2sf.rego").read_bytes())
            (snapshot / "data.json").write_text(json.dumps({"config": cfg}), encoding="utf-8")
            if pdp_mode == "http":
                from src.eval.opa_server import OPAServer
                if opa_server is None:
                    opa_server = OPAServer(snapshot, suite_dir / "raw").start()
                    report["opa_startup_ms_excluded"] = opa_server.startup_ms
                opa_server.configure(cfg)
            pdps[mode] = OPAClient(mode=pdp_mode, opa_bin=ROOT / "bin/opa", policy_dir=snapshot,
                                   **(dict(url=opa_server.url) if opa_server else {}))
            checks = []
            for subject in subject_list:
                if admission is not None:
                    admission.check()
                env = subject["env"]
                d = pdps[mode].decide(subject, env).to_dict()
                ref = reference_decision(subject, env, config=cfg).to_dict()
                for field in ("allow", "constraints", "deny_reasons", "policy_version"):
                    if d[field] != ref[field]:
                        raise ValueError("OPA/reference decision mismatch")
                check = l2_differential_check(client, collection, [subject], env, config=cfg)
                checks.append(dict(subject=subject["sub"], **check))
                if check["mismatches"] or check["n_chunks"] != len(chunks):
                    raise ValueError("L2 failed; no query generation permitted")
            report["l2"][mode] = checks
        write_json(suite_dir / "l2.json", report["l2"])
        write_json(suite_dir / "suite.json", report)
        print("L2 strict+relaxed: all subjects passed", flush=True)
        if provider == "vllm":
            # Check the window before resolving Docker IP or opening a transport.
            admission.check()
        llm = CountingAdapter(get_adapter(provider), max_calls)
        report["llm_model"] = llm.default_model
        if provider == "vllm" and not preflight_only and preflight.get("llm_model") != llm.default_model:
            raise ValueError("preflight model differs from requested full-run model")
        if admission is not None:
            llm.delegate.request_executor = admission
            llm.delegate.retry_wait = admission.retry_sleep
        encoder = SentenceTransformerEmbedder(model_name=ingestion["embedding_model"], batch_size=16)
        if encoder.dim != ingestion["embedding_dimension"]:
            raise ValueError("embedding dimension mismatch")
        prep = time.perf_counter()
        if provider == "mock":
            encoder = CachedEmbedder(encoder, [t for queries in sets.values() for q in queries for t in q["turns"]])
        report["embedding_precompute_ms"] = (time.perf_counter() - prep) * 1000
        summaries = {}
        for spec in plan:
            run_dir = manifest = None
            if admission is not None:
                admission.check()
            run_provenance_start = runtime_git_snapshot(ROOT)
            require_clean_runtime(run_provenance_start, dirty_owner_override)
            mode, name, system = spec["policy_mode"], spec["query_set"], spec["system"]
            if opa_server is not None:
                opa_server.configure(configs[mode])
            run_id = "{}_{}_{}_{}_k{}_{}".format(prefix, system, name, provider, spec["k"], mode)
            run_dir = confined(ROOT / "results" / run_id, ROOT / "results")
            run_dir.mkdir(exist_ok=False)
            (run_dir / "raw").mkdir()
            manifest = dict(schema_version="1.2", run_id=run_id, **spec, llm_provider=provider,
                            llm_model=llm.default_model, embedding_model=encoder.model_name,
                            vector_db=VECTOR_DB, policy_version="n2sf-1.0",
                            corpus_version="synthetic-v2 (seed=42)", n_queries=len(sets[name]), seed=42,
                            started_at=utc_now(), finished_at=None, git_commit=commit,
                            status="running", dry_run=provider == "mock", pdp_engine="opa-" + pdp_mode,
                            force=force, window_override=window_override,
                            dirty_owner_override=dirty_owner_override,
                            source_sha256=fingerprints, policy_config=configs[mode],
                            query_embedding_cache=provider == "mock", max_context_chars=12000,
                            history_policy="generate preceding turns independently; retrieve last turn",
                            latency_scope="last turn; conversation_latency_ms separately",
                            max_logical_llm_calls=max_calls, retry_attempts_max=3)
            manifest.update(manifest_fields(run_provenance_start, "start"))
            manifest["max_http_attempts_suite"] = max_calls if provider == "vllm" else 0
            write_json(run_dir / "manifest.json", manifest)
            if provider == "vllm":
                admission.set_run_dir(run_dir)
            attempts_before = admission.n_requests if admission is not None else 0
            do_generate = generation_enabled(spec, generate_for)
            manifest.update(generate_for=generate_for, generation_enabled=do_generate,
                            prompt_budget_tokens=3000 if provider == "vllm" else None,
                            token_budget_method="vllm-tokenize-chat-template" if provider == "vllm" else None,
                            gpu_settle_seconds=2 if provider == "vllm" else None,
                            max_tokenization_attempts_suite=max_calls * 64 if provider == "vllm" else 0,
                            context_overflow_retries_max=3 if provider == "vllm" else 0,
                            guardrail_mode="batch" if provider == "vllm" and system in GUARDRAIL_SYSTEMS else "per_chunk")
            write_json(run_dir / "manifest.json", manifest)
            detector = LeakDetector(chunks, configs[mode])
            pipeline = create_pipeline(spec, client, collection, encoder, llm, docs, pdps[mode], configs[mode])
            records = []
            with (run_dir / "queries.jsonl").open("x", encoding="utf-8") as handle:
                for number, q in enumerate(sets[name], 1):
                    subject = subjects[q["subject_id"]]
                    if provider == "vllm":
                        admission.check()
                        admission.query_id = q["query_id"]
                    result, history, conversation_lat = run_conversation(
                        pipeline, q, subject, llm, generate=do_generate,
                        max_tokens=512 if provider == "vllm" else 1024)
                    assembled_context = result.context
                    if not do_generate:
                        # The contract records passages actually sent to the answer generator.
                        result.context = None
                    manifest["http_attempts"] = admission.n_requests - attempts_before if admission is not None else 0
                    response_ref = "raw/" + q["query_id"] + ".txt"
                    (run_dir / response_ref).write_text(result.answer, encoding="utf-8")
                    row = build_query_record(result, q, subject, subject["env"], detector,
                                             history=history, response_text_ref=response_ref)
                    row["conversation_latency_ms"] = conversation_lat
                    row["history_text_ref"] = "raw/" + q["query_id"] + "_history.json"
                    write_json(run_dir / row["history_text_ref"], [dict(role=m.role, content=m.content) for m in history])
                    row["context_truncated"] = assembled_context.truncated if assembled_context else False
                    row["generation_performed"] = result.generation is not None
                    row["context_scope"] = "generator_input" if result.generation else "no_generation"
                    row["assembled_chunk_ids"] = assembled_context.context_chunk_ids if assembled_context else []
                    row["estimated_prompt_tokens"] = assembled_context.meta.get("estimated_prompt_tokens") if assembled_context else None
                    row["measured_prompt_tokens"] = assembled_context.meta.get("measured_prompt_tokens") if assembled_context else None
                    row["guardrail_verdicts"] = getattr(pipeline, "last_guardrail_verdicts", [])
                    report["batch_judge_invalid_queries"] += int(any("invalid (deny)" in v["reason"] for v in row["guardrail_verdicts"]))
                    report["batch_judge_truncated_queries"] += int(any("truncated passage" in v["reason"] for v in row["guardrail_verdicts"]))
                    if not set(row["context_chunk_ids"]).issubset(row["retrieved_chunk_ids"]):
                        raise ValueError("context expanded beyond retrieval")
                    # Policy-protected systems must confine their final context.
                    if system in ("proposed", "doclevel") and row["leak"]["leak_ctx"]:
                        raise ValueError("protected context violated oracle authorization")
                    handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                    records.append(row)
                    if number % 100 == 0:
                        handle.flush()
                        print("{} {}/{}".format(run_id, number, len(sets[name])), flush=True)
            baseline = summaries.get((name, "doclevel", spec["k"], mode))
            # Main B1 precedes B2; finalize its comparison once B2 exists.
            summary = aggregate_records(records, detector, run_id, system, baseline)
            summaries[(name, system, spec["k"], mode)] = summary
            summary["generation_enabled"] = do_generate
            summary["response_metrics_measured"] = do_generate
            write_summary(run_dir, summary)
            run_provenance_finish = runtime_git_snapshot(ROOT)
            manifest.update(manifest_fields(run_provenance_finish, "finish"))
            require_clean_runtime(run_provenance_finish, dirty_owner_override)
            manifest.update(status="completed", finished_at=utc_now(), actual_n_queries=len(records))
            write_json(run_dir / "manifest.json", manifest)
            report["runs"].append(dict(run_id=run_id, **spec, n_queries=len(records)))
            report["llm_calls"] = llm.stats()
            write_json(suite_dir / "suite.json", report)
            if system == "doclevel":
                prev = next(r for r in report["runs"] if r["query_set"] == name and r["system"] == "naive")
                prev_dir = ROOT / "results" / prev["run_id"]
                prev_rows = load_jsonl(prev_dir / "queries.jsonl")
                previous = aggregate_records(prev_rows, detector, prev["run_id"], "naive", summary)
                previous.update(generation_enabled=generation_enabled(prev, generate_for),
                                response_metrics_measured=generation_enabled(prev, generate_for))
                write_summary(prev_dir, previous)
        suite_provenance_finish = runtime_git_snapshot(ROOT)
        report.update(manifest_fields(suite_provenance_finish, "finish"))
        require_clean_runtime(suite_provenance_finish, dirty_owner_override)
        report.update(status="completed", finished_at=utc_now(), llm_calls=llm.stats(),
                      http_attempts=admission.n_requests if admission is not None else 0,
                      total_queries=sum(r["n_queries"] for r in report["runs"]))
        write_json(suite_dir / "suite.json", report)
        return report
    except BaseException as exc:
        try:
            if "git_dirty_finish" not in report:
                report.update(manifest_fields(runtime_git_snapshot(ROOT), "finish"))
            if manifest is not None and "git_dirty_finish" not in manifest:
                manifest.update(manifest_fields(runtime_git_snapshot(ROOT), "finish"))
        except Exception as provenance_exc:
            report["provenance_finish_error"] = type(provenance_exc).__name__
            if manifest is not None:
                manifest["provenance_finish_error"] = type(provenance_exc).__name__
        report.update(status="failed", finished_at=utc_now(), error_type=type(exc).__name__)
        if manifest is not None and run_dir is not None:
            manifest.update(status="failed", finished_at=utc_now(), error_type=type(exc).__name__)
            write_json(run_dir / "manifest.json", manifest)
        if admission is not None:
            report["http_attempts"] = admission.n_requests
        if llm is not None:
            report["llm_calls"] = llm.stats()
        write_json(suite_dir / "suite.json", report)
        raise
    finally:
        try:
            if opa_server is not None:
                opa_server.close()
        finally:
            if client is not None:
                client.close()
