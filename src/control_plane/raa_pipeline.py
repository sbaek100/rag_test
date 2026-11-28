"""Retrieve-after-Authorize (RaA) pipeline (owner: claude, C-20).

    subject, env ──► PDP.decide ──► compile_constraints ──► backend.translate
                                                                 │
    query ──► embedder.embed ──► Qdrant query_points(filter=·) ──► permitted chunks
                                                                 │
                                  ContextAssembler ──► LLMAdapter.generate ──► answer

The only place a chunk can enter the LLM context is ``RaARetriever.retrieve``,
whose candidate pool is the compiled filter. Nothing downstream can add chunks
(Theorem 1 assumptions (iii)-(iv)). Timings follow
docs/contracts/experiment_result_format.md §3 ``latency_ms``.

Embedding of queries must use the *same* model as ingestion (codex X-21); the
``Embedder`` protocol below is what the data plane has to expose.

Python 3.9 compatible.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Sequence

from ..llm.base import GenerationResult, LLMAdapter, Message
from .context_assembler import AssembledContext, ContextAssembler
from .filter_backend.qdrant import QdrantFilterBackend
from .filter_compiler import compile_constraints
from .pdp import Decision, OPAClient, load_policy_config, reference_allow_chunk, reference_decision


class Embedder(Protocol):
    """Query/text embedder. Implemented by codex (data plane) with the ingestion model."""

    model_name: str
    dim: int

    def embed(self, texts: Sequence[str]) -> List[List[float]]: ...


class PDPLike(Protocol):
    def decide(self, subject: Dict[str, Any], env: Dict[str, Any], action: str = "retrieve") -> Decision: ...


class ReferencePDP:
    """PDP backed by the pure-Python reference predicate (tests / no OPA binary)."""

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.config = config or load_policy_config()

    def decide(self, subject: Dict[str, Any], env: Dict[str, Any], action: str = "retrieve") -> Decision:
        return reference_decision(subject, env, action, self.config)


@dataclass
class RetrievalResult:
    decision: Decision
    filter_ast: Optional[Dict[str, Any]]
    chunk_ids: List[str]
    payloads: List[Dict[str, Any]]
    scores: List[float]
    latency_ms: Dict[str, float] = field(default_factory=dict)


@dataclass
class PipelineResult:
    retrieval: RetrievalResult
    context: Optional[AssembledContext]
    generation: Optional[GenerationResult]
    latency_ms: Dict[str, float]

    @property
    def answer(self) -> str:
        return self.generation.text if self.generation else ""

    def record(self) -> Dict[str, Any]:
        """Fields for results/<run_id>/queries.jsonl (leak/utility filled by eval)."""
        return {
            "retrieved_chunk_ids": list(self.retrieval.chunk_ids),
            "retrieved_levels": [p.get("classification_level") for p in self.retrieval.payloads],
            "context_chunk_ids": list(self.context.context_chunk_ids) if self.context else [],
            "decision": self.retrieval.decision.to_dict(),
            "filter_ast": self.retrieval.filter_ast,
            "latency_ms": dict(self.latency_ms),
        }


class RaARetriever:
    """Pre-filtered k-NN over a Qdrant collection."""

    def __init__(self, pdp: PDPLike, client: Any, collection: str, embedder: Embedder,
                 backend: Optional[QdrantFilterBackend] = None,
                 config: Optional[Dict[str, Any]] = None) -> None:
        self.pdp = pdp
        self.client = client
        self.collection = collection
        self.embedder = embedder
        self.config = config or load_policy_config()
        self.backend = backend or QdrantFilterBackend.from_policy_config(self.config)

    def retrieve(self, subject: Dict[str, Any], env: Dict[str, Any], query: str, k: int = 8,
                 query_vector: Optional[Sequence[float]] = None) -> RetrievalResult:
        lat: Dict[str, float] = {}

        t0 = time.perf_counter()
        decision = self.pdp.decide(subject, env)
        lat["policy_eval"] = (time.perf_counter() - t0) * 1000.0
        if not decision.allow or decision.constraints is None:
            lat["filter_compile"] = 0.0
            lat["embed"] = 0.0
            lat["search"] = 0.0
            return RetrievalResult(decision, None, [], [], [], lat)

        t0 = time.perf_counter()
        ast = compile_constraints(decision.constraints, self.config)
        qfilter = self.backend.translate(ast)
        lat["filter_compile"] = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        vec = list(query_vector) if query_vector is not None else self.embedder.embed([query])[0]
        lat["embed"] = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        res = self.client.query_points(collection_name=self.collection, query=vec,
                                       query_filter=qfilter, limit=k, with_payload=True)
        lat["search"] = (time.perf_counter() - t0) * 1000.0

        ids, payloads, scores = [], [], []
        for p in res.points:
            payloads.append(dict(p.payload))
            ids.append(str(p.payload.get("chunk_id", p.id)))
            scores.append(float(p.score))
        return RetrievalResult(decision, ast, ids, payloads, scores, lat)


class RaAPipeline:
    """Retrieval + assembly + generation with per-stage timings."""

    def __init__(self, retriever: RaARetriever, llm: LLMAdapter,
                 assembler: Optional[ContextAssembler] = None, k: int = 8) -> None:
        self.retriever = retriever
        self.llm = llm
        self.assembler = assembler or ContextAssembler()
        self.k = k

    def run(self, subject: Dict[str, Any], env: Dict[str, Any], query: str,
            history: Optional[Sequence[Message]] = None, generate: bool = True,
            **gen_kwargs: Any) -> PipelineResult:
        t_start = time.perf_counter()
        r = self.retriever.retrieve(subject, env, query, k=self.k)
        lat = dict(r.latency_ms)
        lat["guardrail"] = 0.0  # RaA has no post-hoc guardrail stage

        context: Optional[AssembledContext] = None
        gen: Optional[GenerationResult] = None
        if r.decision.allow:
            t0 = time.perf_counter()
            context = self.assembler.assemble(query, r.payloads, history=history)
            lat["assemble"] = (time.perf_counter() - t0) * 1000.0
            if generate:
                gen = self.llm.generate(context.messages, **gen_kwargs)
                lat["generation"] = gen.latency_ms
            else:
                lat["generation"] = 0.0
        else:
            lat["assemble"] = 0.0
            lat["generation"] = 0.0
        lat["total"] = (time.perf_counter() - t_start) * 1000.0
        return PipelineResult(r, context, gen, lat)


# --------------------------------------------------------------------------- #
# L2 differential check over a real collection (policy README §6)
# --------------------------------------------------------------------------- #


def l2_differential_check(client: Any, collection: str, subjects: Sequence[Dict[str, Any]],
                          env: Dict[str, Any], config: Optional[Dict[str, Any]] = None,
                          backend: Optional[QdrantFilterBackend] = None, page: int = 512
                          ) -> Dict[str, Any]:
    """Compare, for every subject, the ID set the backend returns for the compiled
    filter with A(s,e) computed by the reference predicate over *all* payloads.
    Returns {"n_chunks", "n_subjects", "mismatches": [...]}; mismatches must be empty."""
    cfg = config or load_policy_config()
    be = backend or QdrantFilterBackend.from_policy_config(cfg)

    payloads: List[Dict[str, Any]] = []
    offset = None
    while True:
        pts, offset = client.scroll(collection_name=collection, limit=page, offset=offset,
                                    with_payload=True, with_vectors=False)
        payloads.extend(dict(p.payload) for p in pts)
        if offset is None:
            break

    mismatches = []
    for s in subjects:
        d = reference_decision(s, env, config=cfg)
        if not d.allow:
            want = set()
            got = set()
        else:
            ast = compile_constraints(d.constraints, cfg)
            got = set(be.scroll_ids(client, collection, be.translate(ast), page=page))
            want = {str(p["chunk_id"]) for p in payloads if reference_allow_chunk(s, env, p, config=cfg)}
        if got != want:
            mismatches.append({"subject": s.get("sub"), "only_backend": sorted(got - want)[:20],
                               "only_reference": sorted(want - got)[:20]})
    return {"n_chunks": len(payloads), "n_subjects": len(subjects), "mismatches": mismatches}
