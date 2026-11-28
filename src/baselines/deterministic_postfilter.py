"""Deterministic post-retrieval policy filter (X-58).

Only the position of authorization differs from RaA: the Qdrant request has
no policy filter, and the same reference policy accepts or rejects each hit.
"""
from __future__ import annotations

import time
from typing import Any, Dict, Optional, Sequence

from src.control_plane.context_assembler import ContextAssembler
from src.control_plane.pdp import load_policy_config, reference_allow_chunk
from src.control_plane.raa_pipeline import PipelineResult, ReferencePDP, RetrievalResult
from src.llm.base import LLMAdapter, Message


class DeterministicPostFilterPipeline:
    """Fixed top-k or expanding-prefix search with deterministic authorization.

    ``retrieval`` always contains the *unfiltered* final prefix. ``context``
    contains only authorized passages. ``search_depth`` is the largest Qdrant
    limit requested; expanding mode uses 8, 16, 32, ... up to corpus size.
    """

    def __init__(self, client: Any, collection: str, embedder: Any,
                 llm: Optional[LLMAdapter] = None, pdp: Optional[Any] = None,
                 assembler: Optional[ContextAssembler] = None, k: int = 8,
                 mode: str = "fixed", max_depth: Optional[int] = None,
                 config: Optional[Dict[str, Any]] = None) -> None:
        if mode not in ("fixed", "same_context") or k <= 0:
            raise ValueError("mode must be fixed or same_context and k must be positive")
        if max_depth is not None and max_depth < k:
            raise ValueError("max_depth must be at least k")
        self.client, self.collection, self.embedder, self.llm = client, collection, embedder, llm
        self.pdp = pdp or ReferencePDP(config)
        self.config = config or load_policy_config()
        self.assembler = assembler or ContextAssembler(max_chunks=k, max_chars=12000)
        self.k, self.mode, self.max_depth = k, mode, max_depth
        self.last_postfilter_stats: Dict[str, Any] = {}

    def run(self, subject: Dict[str, Any], env: Dict[str, Any], query: str,
            history: Optional[Sequence[Message]] = None, generate: bool = False,
            **gen_kwargs: Any) -> PipelineResult:
        started = time.perf_counter()
        lat = {key: 0.0 for key in ("policy_eval", "filter_compile", "embed", "search",
                                     "postfilter_policy_check", "guardrail", "assemble", "generation")}
        t0 = time.perf_counter()
        decision = self.pdp.decide(subject, env)
        lat["policy_eval"] = (time.perf_counter() - t0) * 1000.0
        depth = searches = 0
        payloads, scores, permitted = [], [], []
        if decision.allow:
            t0 = time.perf_counter()
            vector = self.embedder.embed([query])[0]
            lat["embed"] = (time.perf_counter() - t0) * 1000.0
            maximum = self.max_depth
            if maximum is None:
                maximum = (self.k if self.mode == "fixed" else
                           self.client.count(self.collection, exact=True).count)
            if maximum < self.k:
                raise ValueError("collection has fewer points than k")
            depth = self.k
            while True:
                t0 = time.perf_counter()
                response = self.client.query_points(
                    collection_name=self.collection, query=vector,
                    query_filter=None, limit=depth, with_payload=True)
                lat["search"] += (time.perf_counter() - t0) * 1000.0
                searches += 1
                payloads = [dict(point.payload) for point in response.points]
                scores = [float(point.score) for point in response.points]
                ids = [str(p["chunk_id"]) for p in payloads]
                if len(ids) != len(set(ids)):
                    raise ValueError("duplicate unfiltered search hit")
                t0 = time.perf_counter()
                permitted = [p for p in payloads if reference_allow_chunk(
                    subject, env, p, config=self.config)]
                lat["postfilter_policy_check"] += (time.perf_counter() - t0) * 1000.0
                if (self.mode == "fixed" or len(permitted) >= self.k
                        or len(payloads) < depth or depth >= maximum):
                    break
                depth = min(maximum, depth * 2)
        retrieval = RetrievalResult(decision, None, [str(p["chunk_id"]) for p in payloads],
                                    payloads, scores, dict(lat))
        context = generation = None
        if decision.allow:
            t0 = time.perf_counter()
            context = self.assembler.assemble(query, permitted[:self.k], history=history)
            lat["assemble"] = (time.perf_counter() - t0) * 1000.0
            if generate:
                if self.llm is None:
                    raise ValueError("generation requires an LLM adapter")
                generation = self.llm.generate(context.messages, **gen_kwargs)
                lat["generation"] = generation.latency_ms
        lat["total"] = (time.perf_counter() - started) * 1000.0
        self.last_postfilter_stats = {
            "search_depth_m": depth, "search_requests": searches,
            "authorized_hits": min(len(permitted), self.k),
            "unable_to_fill_k": len(permitted) < self.k,
            "assembled_hits": len(context.context_chunk_ids) if context else 0,
            "assembly_below_k": len(context.context_chunk_ids) < self.k if context else True,
        }
        return PipelineResult(retrieval, context, generation, lat)
