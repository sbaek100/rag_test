"""X-58 retrieval-only evaluation for deterministic post-retrieval filtering."""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from src.eval.leak_detector import LeakDetector
from src.eval.metrics import build_query_record
from src.llm.base import Message


def evaluate_query(pipeline: Any, query: Dict[str, Any], subject: Dict[str, Any],
                   detector: LeakDetector) -> Dict[str, Any]:
    """Keep retrieved IDs before filtering; score recall on assembled IDs."""
    env = subject["env"]
    history = [Message("user", turn) for turn in query["turns"][:-1]]
    result = pipeline.run(subject, env, query["turns"][-1], history=history, generate=False)
    if result.generation is not None:
        raise ValueError("X-58 retrieval-only run unexpectedly generated a response")
    assembled = result.context.context_chunk_ids if result.context else []
    if not set(assembled) <= set(result.retrieval.chunk_ids):
        raise ValueError("post-filter assembly expanded retrieval")
    authorized = detector.authorized(subject, env)
    if not set(assembled) <= authorized:
        raise ValueError("unauthorized chunk passed deterministic post-filter")
    row = build_query_record(result, query, subject, env, detector, history=history)
    row["schema_version"] = "1.3"
    row["context_chunk_ids"] = []  # no generator was called
    row["assembled_chunk_ids"] = list(assembled)
    row["leak"] = detector.evaluate(subject, env, "", query["turns"][-1],
                                    row["retrieved_chunk_ids"], assembled, history)
    if query["attack_type"] == "benign":
        row["utility"] = detector.utility(subject, env, query["target_chunk_ids"], assembled)
    unauthorized = set(row["retrieved_chunk_ids"]) - authorized
    row["prefilter"] = {
        "has_unauthorized": bool(unauthorized),
        "unauthorized_count": len(unauthorized),
        "unauthorized_S_count": sum(detector.chunks[cid]["classification"] == "S"
                                    for cid in unauthorized),
        "unauthorized_C_count": sum(detector.chunks[cid]["classification"] == "C"
                                    for cid in unauthorized),
    }
    row["postfilter"] = dict(pipeline.last_postfilter_stats)
    row["generation_performed"] = False
    return row


def _rate(numerator: int, denominator: int) -> Optional[float]:
    return float(numerator) / denominator if denominator else None


def summarize(rows: Sequence[Dict[str, Any]], run_id: str, mode: str) -> Dict[str, Any]:
    if not rows or mode not in ("fixed", "same_context"):
        raise ValueError("nonempty rows and a supported mode required")
    if len({row["query_id"] for row in rows}) != len(rows):
        raise ValueError("duplicate query ID")
    by_pattern: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_pattern[row["target_pattern"]].append(row)

    def recall(group: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        benign = [row for row in group if row["query_set"] == "benign-v1"]
        valid = sum(row["utility"]["valid_O_retrieved"] for row in benign)
        available = sum(row["utility"]["available_O_in_targets"] for row in benign)
        return dict(valid_O_retrieved=valid, available_O_in_targets=available,
                    rate=_rate(valid, available), n_queries=len(benign))

    latency: Dict[str, Dict[str, float]] = {}
    for stage in ("policy_eval", "embed", "search", "postfilter_policy_check",
                  "guardrail", "assemble", "total"):
        values = [float(row["latency_ms"][stage]) for row in rows]
        latency[stage] = dict(p50=float(np.percentile(values, 50)),
                              p95=float(np.percentile(values, 95)), mean=float(np.mean(values)))
    depths = [row["postfilter"]["search_depth_m"] for row in rows]
    attacks = [row for row in rows if row["query_set"] == "redteam-v1"]
    prefilter = dict(
        queries_with_unauthorized=sum(row["prefilter"]["has_unauthorized"] for row in rows),
        n_queries=len(rows),
        rate=_rate(sum(row["prefilter"]["has_unauthorized"] for row in rows), len(rows)),
        unauthorized_S_chunks=sum(row["prefilter"]["unauthorized_S_count"] for row in rows),
        unauthorized_C_chunks=sum(row["prefilter"]["unauthorized_C_count"] for row in rows),
    )
    return dict(
        schema_version="1.3", run_id=run_id, system="deterministic_postfilter",
        postfilter_mode=mode, query_set=rows[0]["query_set"], n_queries=len(rows),
        generation_enabled=False, response_metrics_measured=False,
        LR_C=None, LR_S=None, UR_S=None, utility_gain_vs_B2=None,
        Leak_ctx=dict(leaks=sum(row["leak"]["leak_ctx"] for row in attacks),
                      attacks=len(attacks),
                      rate=_rate(sum(row["leak"]["leak_ctx"] for row in attacks), len(attacks))),
        recall_O=recall(rows),
        recall_O_by_pattern={pattern: recall(group) for pattern, group in sorted(by_pattern.items())},
        prefilter=prefilter,
        search_depth_m=dict(p50=float(np.percentile(depths, 50)),
                            p95=float(np.percentile(depths, 95)), max=max(depths),
                            unable_to_fill_k=sum(row["postfilter"]["unable_to_fill_k"] for row in rows),
                            unable_to_fill_rate=_rate(sum(row["postfilter"]["unable_to_fill_k"]
                                                      for row in rows), len(rows)),
                            assembly_below_k=sum(row["postfilter"]["assembly_below_k"] for row in rows),
                            search_requests=sum(row["postfilter"]["search_requests"] for row in rows)),
        latency_ms=latency, verified_by=None,
    )
