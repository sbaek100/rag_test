"""Filter AST -> ``qdrant_client.models.Filter`` (owner: claude, C-11).

Lowering rules (verified by codex in X-10, scripts/probe_vector_filters.py):

    eq        -> FieldCondition(key, match=MatchValue(value))
    lte       -> FieldCondition(key, range=Range(lte=value))
    in        -> FieldCondition(key, match=MatchAny(any=[...]))
    subset_of -> Qdrant has no subset predicate. With the finite tag
                 vocabulary V (policy/data.json), ``A ⊆ T`` is equivalent to
                 "A contains no element of V \\ T", i.e.
                 Filter(must_not=[FieldCondition(key, match=MatchAny(any=V\\T))]).
                 If V \\ T is empty the condition is vacuous and omitted.
                 An empty/missing array trivially passes, matching evaluate_ast.
    and       -> Filter(must=[...])
    or        -> Filter(should=[...])   (at least one must match)

Correctness of the subset_of lowering relies on every stored tag being in V.
Ingestion (codex X-21) must validate tags against ``data.config.need_to_know_tags``;
``QdrantFilterBackend.check_vocabulary`` is provided for that.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence

from qdrant_client import models

from ..filter_compiler import forbidden_tags, validate_ast

# Fields whose subset_of lowering needs a vocabulary, and where to find it in config.
VOCAB_SOURCES = {
    "need_to_know": "need_to_know_tags",
    "need_to_know_union": "need_to_know_tags",
    "departments": "departments",
}


class QdrantFilterBackend:
    """Translate the neutral Filter AST into a Qdrant ``Filter``."""

    name = "qdrant"

    def __init__(self, vocabularies: Dict[str, Sequence[str]]) -> None:
        """``vocabularies`` maps array field name -> finite vocabulary, e.g.
        ``{"need_to_know": config["need_to_know_tags"], "departments": config["departments"]}``."""
        self.vocabularies = {k: list(v) for k, v in vocabularies.items()}

    @classmethod
    def from_policy_config(cls, config: Dict[str, Any]) -> "QdrantFilterBackend":
        vocab = {}
        for field, cfg_key in VOCAB_SOURCES.items():
            if cfg_key in config:
                vocab[field] = list(config[cfg_key])
        return cls(vocab)

    # ------------------------------------------------------------------ #

    def translate(self, node: Dict[str, Any]) -> models.Filter:
        validate_ast(node)
        return self._node(node)

    def _node(self, node: Dict[str, Any]) -> models.Filter:
        if "and" in node:
            must: List[Any] = []
            must_not: List[Any] = []
            for child in node["and"]:
                sub = self._node(child)
                # Flatten pure-must / pure-must_not children into this level.
                if sub.should is None and sub.min_should is None:
                    must.extend(sub.must or [])
                    must_not.extend(sub.must_not or [])
                else:
                    must.append(sub)
            return models.Filter(must=must or None, must_not=must_not or None)
        if "or" in node:
            return models.Filter(should=[self._node(c) for c in node["or"]])
        return self._leaf(node)

    def _leaf(self, node: Dict[str, Any]) -> models.Filter:
        field, op, value = node["field"], node["op"], node["value"]
        if op == "eq":
            if isinstance(value, list):
                if not value:
                    return models.Filter(must=[models.IsEmptyCondition(is_empty=models.PayloadField(key=field))])
                raise ValueError("eq on non-empty list is not supported; use subset_of/in")
            return models.Filter(must=[models.FieldCondition(key=field, match=models.MatchValue(value=value))])
        if op == "lte":
            return models.Filter(must=[models.FieldCondition(key=field, range=models.Range(lte=value))])
        if op == "in":
            if not value:
                # IN [] matches nothing: express as "field must equal an impossible sentinel".
                return models.Filter(must=[models.FieldCondition(key=field, match=models.MatchAny(any=["__none__"]))])
            return models.Filter(must=[models.FieldCondition(key=field, match=models.MatchAny(any=list(value)))])
        if op == "subset_of":
            vocab = self.vocabularies.get(field)
            if vocab is None:
                raise ValueError("subset_of on %r needs a vocabulary; pass it to QdrantFilterBackend" % field)
            forbidden = forbidden_tags(value, vocab)
            if not forbidden:
                # Everything in V is allowed: vacuous. Return an always-true filter.
                return models.Filter(must=[])
            return models.Filter(must_not=[models.FieldCondition(key=field, match=models.MatchAny(any=forbidden))])
        raise ValueError("unknown op %r" % op)

    # ------------------------------------------------------------------ #

    def check_vocabulary(self, records: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Return records whose array fields contain tags outside the vocabulary.
        Must be empty before ingestion, otherwise subset_of lowering is unsound."""
        bad = []
        for r in records:
            for field, vocab in self.vocabularies.items():
                vals = r.get(field)
                if isinstance(vals, (list, tuple, set)) and not set(vals) <= set(vocab):
                    bad.append({"record": r.get("chunk_id") or r.get("doc_id"), "field": field,
                                "unknown": sorted(set(vals) - set(vocab))})
        return bad

    @staticmethod
    def scroll_ids(client: Any, collection: str, qfilter: models.Filter,
                   id_key: str = "chunk_id", page: int = 256) -> List[str]:
        """All payload IDs matching ``qfilter`` (no vector; for differential tests)."""
        out: List[str] = []
        offset: Optional[Any] = None
        while True:
            points, offset = client.scroll(collection_name=collection, scroll_filter=qfilter,
                                           limit=page, offset=offset, with_payload=True, with_vectors=False)
            out.extend(str(p.payload[id_key]) for p in points)
            if offset is None:
                break
        return out
