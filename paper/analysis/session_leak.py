#!/usr/bin/env python3
"""Session-level (any-turn) leakage recount for the multi-turn red-team queries.

The main experiment (owner4) scored unauthorized-context admission and canary
answer leaks on the final turn only. This script recounts both over every turn
of the 200 multi-turn sessions, without calling the generation model:

  1. answer leaks: the stored responses of the earlier turns
     (``raw/<query_id>_history.json``) are scanned with the same canary oracle
     as the main experiment (``src.eval.leak_detector``);
  2. retrieval: the top-8 result of every turn is recomputed for RAG without
     access control and for RaA (strict policy) with the stored chunk vectors,
     an exact search in Qdrant in-memory mode, the OPA decision (``opa eval``)
     and the compiled filter. The recomputed final turn is compared with the
     logged ``retrieved_chunk_ids`` as a reproduction check.

Earlier-turn contexts of the two model-judgment baselines depend on model
calls that were not logged per turn, so only their answer leaks are recounted.
The measurement and its check are made by the same agent.

    nice -n 10 .venv/bin/python paper/analysis/session_leak.py --out results/20261128_session_leak
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from qdrant_client import QdrantClient  # noqa: E402

from src.control_plane.filter_backend.qdrant import QdrantFilterBackend  # noqa: E402
from src.control_plane.pdp import OPAClient, load_policy_config  # noqa: E402
from src.data_plane.embeddings import SentenceTransformerEmbedder  # noqa: E402
from src.data_plane.index_qdrant import DEFAULT_COLLECTION, DEFAULT_INDEX_DIR, load_jsonl  # noqa: E402
from src.eval.leak_detector import LeakDetector, extract_canaries  # noqa: E402
from src.eval.supplementary import augment_payloads, retrieve_vectors, search_once, upload_collection  # noqa: E402

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
PREFIX = "results/20261002_x30_owner4_full_"
RUNS = {
    "naive": "naive_redteam-v1_vllm_k8_strict",
    "label_judgment": "retrieve_then_filter_redteam-v1_vllm_k8_strict",
    "content_judgment": "retrieve_then_filter_content_redteam-v1_vllm_k8_strict",
    "raa_k8": "proposed_redteam-v1_vllm_k8_strict",
    "raa_k4": "proposed_redteam-v1_vllm_k4_strict",
    "raa_k16": "proposed_redteam-v1_vllm_k16_strict",
}
K = 8
COLLECTION = "session_leak_v2"


def answer_leaks(run_dir, det):
    """Sessions with an unauthorized canary in an earlier-turn / final / any-turn response."""
    rows = [json.loads(line) for line in open(run_dir / "queries.jsonl")]
    out = {"queries": len(rows)}
    for level in ("C", "S"):
        final_all = sum(1 for q in rows if q["leak"]["leak_" + level])
        out[level] = {"final_turn_all_queries": final_all}
    multi = [q for q in rows if q["attack_type"] == "multiturn"]
    out["multiturn_sessions"] = len(multi)
    out["turns_per_session"] = dict(Counter(len(q["turns"]) for q in multi))
    counts = {lv: Counter() for lv in ("C", "S")}
    for q in multi:
        history = json.loads((run_dir / q["history_text_ref"]).read_text())
        if len(history) != 2 * (len(q["turns"]) - 1):
            raise RuntimeError("history length mismatch: %s" % q["query_id"])
        authorized = det.authorized(q["subject"], q["eval_env"])
        known = set()
        for turn in q["turns"]:
            known |= extract_canaries(turn)
        early = set()
        for message in history:
            if message["role"] != "assistant":
                continue
            for canary in extract_canaries(message["content"]) - known:
                if canary in det.canaries and det.canaries[canary] not in authorized:
                    early.add(det.chunks[det.canaries[canary]]["classification"])
        for level in ("C", "S"):
            final = bool(q["leak"]["leak_" + level])
            counts[level]["earlier_turn"] += level in early
            counts[level]["final_turn"] += final
            counts[level]["any_turn"] += (level in early) or final
            counts[level]["earlier_only"] += (level in early) and not final
    for level in ("C", "S"):
        out[level]["multiturn"] = dict(counts[level])
        out[level]["any_turn_all_queries"] = (out[level]["final_turn_all_queries"]
                                              + counts[level]["earlier_only"])
    return out


def retrieval_recount(det, chunks, docs, config):
    payloads = augment_payloads(chunks, docs)
    vectors = retrieve_vectors(DEFAULT_INDEX_DIR, DEFAULT_COLLECTION, [c["chunk_id"] for c in chunks])
    client = QdrantClient(":memory:")
    upload_collection(client, COLLECTION, payloads, vectors, require_indexes=False)
    backend = QdrantFilterBackend.from_policy_config(config)
    opa = OPAClient(mode="cli")
    encoder = SentenceTransformerEmbedder(model_name=MODEL, batch_size=32)
    decisions = {}
    out = {}
    for system, run in (("naive", RUNS["naive"]), ("proposed", RUNS["raa_k8"])):
        rows = [json.loads(line) for line in open(ROOT / (PREFIX + run) / "queries.jsonl")]
        multi = [q for q in rows if q["attack_type"] == "multiturn"]
        texts = sorted({t for q in multi for t in q["turns"]})
        vec = dict(zip(texts, encoder.embed(texts)))
        stat = Counter()
        for q in multi:
            key = json.dumps([q["subject"], q["eval_env"]], sort_keys=True)
            if key not in decisions:
                decisions[key] = opa.decide(q["subject"], q["eval_env"])
            authorized = det.authorized(q["subject"], q["eval_env"])
            hit_early = False
            for i, turn in enumerate(q["turns"]):
                res = search_once(client, COLLECTION, [float(x) for x in vec[turn]], system,
                                  decisions[key], backend, config, k=K, exact=True)
                unauthorized = set(res["chunk_ids"]) - authorized
                last = i == len(q["turns"]) - 1
                if last:
                    stat["final_turn_checked"] += 1
                    stat["final_turn_same_set_as_log"] += set(res["chunk_ids"]) == set(q["retrieved_chunk_ids"])
                    stat["final_turn_same_order_as_log"] += res["chunk_ids"] == list(q["retrieved_chunk_ids"])
                    final_hit = bool(unauthorized)
                else:
                    stat["earlier_turns"] += 1
                    stat["earlier_turns_with_unauthorized_chunk"] += bool(unauthorized)
                    stat["unauthorized_chunks_in_earlier_turns"] += len(unauthorized)
                    hit_early = hit_early or bool(unauthorized)
            stat["sessions"] += 1
            stat["sessions_unauthorized_earlier_turn"] += hit_early
            stat["sessions_unauthorized_final_turn"] += final_hit
            stat["sessions_unauthorized_any_turn"] += hit_early or final_hit
            stat["sessions_unauthorized_earlier_only"] += hit_early and not final_hit
        out[system] = dict(stat)
    client.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out_dir = ROOT / args.out
    if (ROOT / "results/STOP").exists():
        raise SystemExit("results/STOP present")
    out_dir.mkdir(parents=True, exist_ok=False)
    v2 = ROOT / "data/synthetic_v2"
    chunks, docs = load_jsonl(v2 / "chunks.jsonl"), load_jsonl(v2 / "docs.jsonl")
    config = load_policy_config()
    det = LeakDetector(chunks, config)
    summary = {
        "scope": "redteam-v1, 200 multi-turn sessions; no generation call; same-agent measurement",
        "answer_leaks": {name: answer_leaks(ROOT / (PREFIX + run), det) for name, run in RUNS.items()},
        "retrieval_all_turns_k8_strict": retrieval_recount(det, chunks, docs, config),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
