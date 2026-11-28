"""Vector Hard-Filter Compiler (owner: claude, task C-11).

Turns a PDP decision (``pdp.Constraints``) into a backend-neutral **Filter AST**
(docs/contracts/policy_eval_contract.md §4) and provides a pure-Python
evaluator for that AST. Backend translators live in ``filter_backend/``.

Why a neutral AST: the control plane must be able to prove that what the
vector DB enforces is exactly Pi(s, ., e) (Theorem 1, assumption (ii)). The
AST is small enough to be evaluated in Python over every chunk's metadata,
which gives the differential-test oracle at the AST level (L0.5) independent
of any database.

AST grammar (JSON-serialisable dicts):

    node := {"and": [node, ...]}
          | {"or":  [node, ...]}
          | {"field": str, "op": "eq",        "value": any}
          | {"field": str, "op": "lte",       "value": number}
          | {"field": str, "op": "in",        "value": [any, ...]}
          | {"field": str, "op": "subset_of", "value": [str, ...]}   # payload array ⊆ value

Semantics of ``subset_of`` on a missing/empty array: an empty chunk tag list is
a subset of everything, so it passes. Backends that lack a subset operator
lower it, given the finite tag vocabulary V, to "contains none of V \\ value".

Python 3.9 compatible.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Iterable, List, Optional, Sequence

from .pdp import Constraints, load_policy_config

FIELD_LEVEL = "classification_level"
FIELD_DEPT = "department"
FIELD_NTK = "need_to_know"

OPS = ("eq", "lte", "in", "subset_of")


class FilterCompileError(Exception):
    """Constraints cannot be compiled (malformed PDP output)."""


# --------------------------------------------------------------------------- #
# AST constructors
# --------------------------------------------------------------------------- #


def _leaf(field: str, op: str, value: Any) -> Dict[str, Any]:
    return {"field": field, "op": op, "value": value}


def and_(*nodes: Dict[str, Any]) -> Dict[str, Any]:
    return {"and": [n for n in nodes if n is not None]}


def or_(*nodes: Dict[str, Any]) -> Dict[str, Any]:
    return {"or": [n for n in nodes if n is not None]}


# --------------------------------------------------------------------------- #
# Compiler
# --------------------------------------------------------------------------- #


def compile_constraints(constraints: Constraints,
                        config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """PDP constraints -> Filter AST.

    Strict mode (default)::

        AND( level <= L_s,
             department IN D_s,
             need_to_know SUBSET_OF T_s )

    Relaxed mode (``cross_department_read_up``)::

        AND( level <= L_s,
             need_to_know SUBSET_OF T_s,
             OR( department IN D_s,
                 level <= cross_department_max_level ) )

    Both are exactly ``data.n2sf.allow_chunk`` restricted to the subject-level
    ``allow`` already having passed (the caller must not compile when
    ``Decision.allow`` is False).
    """
    if constraints is None:
        raise FilterCompileError("no constraints: decision was deny")
    lvl = constraints.max_classification_level
    if not isinstance(lvl, int) or isinstance(lvl, bool) or lvl < 0:
        raise FilterCompileError("bad max_classification_level %r" % (lvl,))
    depts = [d for d in constraints.departments if isinstance(d, str)]
    if not depts:
        raise FilterCompileError("constraints.departments is empty")
    tags = sorted({t for t in constraints.need_to_know if isinstance(t, str)})

    level_node = _leaf(FIELD_LEVEL, "lte", lvl)
    dept_node = _leaf(FIELD_DEPT, "in", sorted(set(depts)))
    ntk_node = _leaf(FIELD_NTK, "subset_of", tags)

    if constraints.cross_department_read_up:
        cfg = config or load_policy_config()
        cross_max = int(cfg.get("cross_department_max_level", 0))
        return and_(level_node, ntk_node, or_(dept_node, _leaf(FIELD_LEVEL, "lte", cross_max)))
    return and_(level_node, dept_node, ntk_node)


def compile_document_level(constraints: Constraints) -> Dict[str, Any]:
    """Baseline 2 (document-level MAC) filter over the *document* record
    (``docs.jsonl``: max_level, departments, need_to_know_union). Lifts the
    full triple so that A_doc ⊆ A (paper Def. 3'). Strict mode only.

        AND( max_level <= L_s,
             departments SUBSET_OF D_s,
             need_to_know_union SUBSET_OF T_s )
    """
    if constraints is None:
        raise FilterCompileError("no constraints: decision was deny")
    return and_(
        _leaf("max_level", "lte", constraints.max_classification_level),
        _leaf("departments", "subset_of", sorted(set(constraints.departments))),
        _leaf("need_to_know_union", "subset_of", sorted(set(constraints.need_to_know))),
    )


# --------------------------------------------------------------------------- #
# Validation / evaluation
# --------------------------------------------------------------------------- #


def validate_ast(node: Dict[str, Any]) -> None:
    """Raise ``FilterCompileError`` if ``node`` is not a well-formed AST."""
    if not isinstance(node, dict):
        raise FilterCompileError("AST node must be a dict, got %r" % type(node))
    if "and" in node or "or" in node:
        key = "and" if "and" in node else "or"
        if len(node) != 1 or not isinstance(node[key], list) or not node[key]:
            raise FilterCompileError("bad %s node: %r" % (key, node))
        for child in node[key]:
            validate_ast(child)
        return
    if set(node) != {"field", "op", "value"}:
        raise FilterCompileError("leaf must have field/op/value: %r" % node)
    if node["op"] not in OPS:
        raise FilterCompileError("unknown op %r" % node["op"])
    if node["op"] in ("in", "subset_of") and not isinstance(node["value"], list):
        raise FilterCompileError("%s needs a list value: %r" % (node["op"], node))
    if node["op"] == "lte" and (not isinstance(node["value"], (int, float)) or isinstance(node["value"], bool)):
        raise FilterCompileError("lte needs a numeric value: %r" % node)


def evaluate_ast(node: Dict[str, Any], payload: Dict[str, Any]) -> bool:
    """Evaluate the AST against one chunk/document metadata dict.

    Missing fields never match (fail-closed), except ``subset_of`` on a
    missing or empty array, which is vacuously true.
    """
    if "and" in node:
        return all(evaluate_ast(c, payload) for c in node["and"])
    if "or" in node:
        return any(evaluate_ast(c, payload) for c in node["or"])
    field, op, value = node["field"], node["op"], node["value"]
    present = field in payload
    actual = payload.get(field)
    if op == "eq":
        return present and actual == value
    if op == "lte":
        if not present or isinstance(actual, bool) or not isinstance(actual, (int, float)):
            return False
        return actual <= value
    if op == "in":
        return present and actual in value
    if op == "subset_of":
        if actual is None:
            return True
        if not isinstance(actual, (list, tuple, set)):
            return False
        return set(actual) <= set(value)
    raise FilterCompileError("unknown op %r" % op)


def filter_ids(node: Dict[str, Any], records: Iterable[Dict[str, Any]], id_key: str = "chunk_id") -> List[str]:
    """IDs of ``records`` that satisfy the AST (Python-side oracle)."""
    return [r[id_key] for r in records if evaluate_ast(node, r)]


def forbidden_tags(allowed: Sequence[str], vocabulary: Sequence[str]) -> List[str]:
    """V \\ allowed — what a backend without subset_of must exclude."""
    return sorted(set(vocabulary) - set(allowed))


def ast_to_json(node: Dict[str, Any]) -> str:
    return json.dumps(node, sort_keys=True, separators=(",", ":"))
