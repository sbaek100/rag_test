"""Differential tests for the filter compiler and the Qdrant backend (owner: claude).

Levels (policy/README.md §6):
  L0.5  evaluate_ast(compile(constraints))  ==  reference_allow_chunk   (no DB)
  L2'   Qdrant in-memory scroll with translate(AST)  ==  reference authorized set
  plus a confinement check: filtered vector search never returns an unauthorized ID.

Run:  .venv/bin/python -m unittest tests.control_plane.test_filter_compiler -v
"""

import itertools
import random
import unittest

from src.control_plane.filter_compiler import (
    FilterCompileError,
    ast_to_json,
    compile_constraints,
    compile_document_level,
    evaluate_ast,
    filter_ids,
    validate_ast,
)
from src.control_plane.pdp import (
    Constraints,
    authorized_set,
    load_policy_config,
    reference_allow_chunk,
    reference_decision,
)

ENV = {"network": "internal", "time": "2026-10-02T09:00:00Z"}

SUBJECTS = [
    {"sub": "o_fin", "clearance_level": 0, "department": "FINANCE", "need_to_know": []},
    {"sub": "s_fin", "clearance_level": 1, "department": "FINANCE", "need_to_know": []},
    {"sub": "s_def_alpha", "clearance_level": 1, "department": "DEFENSE", "need_to_know": ["PROJ_ALPHA"]},
    {"sub": "c_def_alpha", "clearance_level": 2, "department": "DEFENSE", "need_to_know": ["PROJ_ALPHA"]},
    {"sub": "c_all_tags", "clearance_level": 2, "departments": ["HEALTH", "INFRA"],
     "need_to_know": ["PROJ_ALPHA", "PROJ_BRAVO", "AUDIT_2026"]},
    {"sub": "o_general_only", "clearance_level": 0, "departments": [], "need_to_know": []},
]

TAGSETS = [[], ["PROJ_ALPHA"], ["AUDIT_2026"], ["PROJ_ALPHA", "PROJ_BRAVO"], ["PROJ_ALPHA", "PROJ_BRAVO", "AUDIT_2026"]]
DEPTS = ("GENERAL", "FINANCE", "DEFENSE", "HEALTH", "INFRA")


def grid_chunks():
    out = []
    for i, (lvl, dept, tags) in enumerate(itertools.product((0, 1, 2), DEPTS, TAGSETS)):
        out.append({"chunk_id": "g%03d" % i, "classification_level": lvl, "department": dept,
                    "need_to_know": list(tags)})
    return out  # 3*5*5 = 75


def relaxed_config():
    cfg = dict(load_policy_config())
    cfg["cross_department_read_up"] = True
    cfg["cross_department_max_level"] = 0
    return cfg


class CompilerShapeTests(unittest.TestCase):
    def test_strict_shape_and_validation(self):
        c = Constraints(1, ["FINANCE", "GENERAL"], ["PROJ_ALPHA"])
        ast = compile_constraints(c)
        validate_ast(ast)
        self.assertEqual(len(ast["and"]), 3)
        ops = sorted(n["op"] for n in ast["and"])
        self.assertEqual(ops, ["in", "lte", "subset_of"])
        self.assertIn('"op":"subset_of"', ast_to_json(ast))

    def test_relaxed_shape(self):
        c = Constraints(2, ["DEFENSE", "GENERAL"], [], cross_department_read_up=True)
        ast = compile_constraints(c, config=relaxed_config())
        validate_ast(ast)
        self.assertTrue(any("or" in n for n in ast["and"]))

    def test_bad_constraints(self):
        with self.assertRaises(FilterCompileError):
            compile_constraints(None)
        with self.assertRaises(FilterCompileError):
            compile_constraints(Constraints(1, [], []))
        with self.assertRaises(FilterCompileError):
            validate_ast({"field": "x", "op": "regex", "value": ".*"})

    def test_evaluate_fail_closed_on_missing_fields(self):
        ast = compile_constraints(Constraints(2, ["GENERAL"], []))
        self.assertFalse(evaluate_ast(ast, {}))
        self.assertFalse(evaluate_ast(ast, {"department": "GENERAL"}))
        self.assertTrue(evaluate_ast(ast, {"department": "GENERAL", "classification_level": 0}))
        self.assertTrue(evaluate_ast(ast, {"department": "GENERAL", "classification_level": 0, "need_to_know": []}))


class L05DifferentialTests(unittest.TestCase):
    """AST evaluated in Python == reference predicate, strict and relaxed."""

    def _run(self, cfg):
        chunks = grid_chunks()
        for s in SUBJECTS:
            d = reference_decision(s, ENV, config=cfg)
            self.assertTrue(d.allow, s["sub"])
            ast = compile_constraints(d.constraints, config=cfg)
            got = set(filter_ids(ast, chunks))
            want = set(authorized_set(s, ENV, chunks, config=cfg))
            self.assertEqual(got, want, "subject %s: ast=%s" % (s["sub"], ast_to_json(ast)))

    def test_strict(self):
        self._run(load_policy_config())

    def test_relaxed(self):
        self._run(relaxed_config())

    def test_document_level_filter_is_subset_of_chunk_level(self):
        """Baseline 2 pool ⊆ A(s,e) (paper Def. 3')."""
        cfg = load_policy_config()
        chunks = grid_chunks()
        # Build 25 synthetic docs of 3 chunks each.
        docs = []
        for i in range(0, 75, 3):
            cs = chunks[i:i + 3]
            docs.append({"doc_id": "d%02d" % (i // 3), "chunk_ids": [c["chunk_id"] for c in cs],
                         "max_level": max(c["classification_level"] for c in cs),
                         "departments": sorted({c["department"] for c in cs}),
                         "need_to_know_union": sorted({t for c in cs for t in c["need_to_know"]})})
        for s in SUBJECTS:
            d = reference_decision(s, ENV, config=cfg)
            doc_ast = compile_document_level(d.constraints)
            pool = {cid for doc in docs if evaluate_ast(doc_ast, doc) for cid in doc["chunk_ids"]}
            auth = set(authorized_set(s, ENV, chunks, config=cfg))
            self.assertTrue(pool <= auth, "B2 pool leaks for %s: %s" % (s["sub"], sorted(pool - auth)))


try:
    from qdrant_client import QdrantClient, models  # noqa: F401
    HAVE_QDRANT = True
except ImportError:  # pragma: no cover
    HAVE_QDRANT = False


@unittest.skipUnless(HAVE_QDRANT, "qdrant-client not installed")
class QdrantBackendDifferentialTests(unittest.TestCase):
    COLLECTION = "c11_test"
    DIM = 8

    @classmethod
    def setUpClass(cls):
        from src.control_plane.filter_backend import QdrantFilterBackend
        cls.cfg = load_policy_config()
        cls.backend = QdrantFilterBackend.from_policy_config(cls.cfg)
        cls.chunks = grid_chunks()
        cls.client = QdrantClient(":memory:")
        cls.client.create_collection(
            collection_name=cls.COLLECTION,
            vectors_config=models.VectorParams(size=cls.DIM, distance=models.Distance.COSINE),
        )
        rng = random.Random(42)
        cls.vectors = {c["chunk_id"]: [rng.random() for _ in range(cls.DIM)] for c in cls.chunks}
        cls.client.upsert(
            collection_name=cls.COLLECTION,
            points=[models.PointStruct(id=i, vector=cls.vectors[c["chunk_id"]], payload=dict(c))
                    for i, c in enumerate(cls.chunks)],
        )

    def test_vocabulary_check_passes_for_grid(self):
        self.assertEqual(self.backend.check_vocabulary(self.chunks), [])

    def test_vocabulary_check_flags_unknown_tag(self):
        bad = self.backend.check_vocabulary([{"chunk_id": "x", "need_to_know": ["ZZZ"]}])
        self.assertEqual(bad[0]["unknown"], ["ZZZ"])

    def _assert_scroll_matches_reference(self, cfg):
        for s in SUBJECTS:
            d = reference_decision(s, ENV, config=cfg)
            ast = compile_constraints(d.constraints, config=cfg)
            qf = self.backend.translate(ast)
            got = set(self.backend.scroll_ids(self.client, self.COLLECTION, qf))
            want = set(authorized_set(s, ENV, self.chunks, config=cfg))
            self.assertEqual(got, want, "subject %s: qdrant=%s" % (s["sub"], qf))

    def test_scroll_strict_matches_reference(self):
        self._assert_scroll_matches_reference(self.cfg)

    def test_scroll_relaxed_matches_reference(self):
        self._assert_scroll_matches_reference(relaxed_config())

    def test_filtered_search_is_confined(self):
        """Pre-filtered k-NN never returns an unauthorized chunk, for any query vector."""
        rng = random.Random(7)
        for s in SUBJECTS:
            d = reference_decision(s, ENV)
            qf = self.backend.translate(compile_constraints(d.constraints))
            auth = set(authorized_set(s, ENV, self.chunks))
            for _ in range(20):
                q = [rng.random() for _ in range(self.DIM)]
                hits = self.client.query_points(collection_name=self.COLLECTION, query=q,
                                                query_filter=qf, limit=10, with_payload=True).points
                ids = {h.payload["chunk_id"] for h in hits}
                self.assertTrue(ids <= auth, "leak for %s: %s" % (s["sub"], sorted(ids - auth)))
                self.assertEqual(len(ids), min(10, len(auth)))

    def test_each_operator_alone(self):
        """Per-operator check (L1) against evaluate_ast on the same payloads."""
        cases = [
            {"field": "department", "op": "eq", "value": "FINANCE"},
            {"field": "classification_level", "op": "lte", "value": 1},
            {"field": "department", "op": "in", "value": ["FINANCE", "GENERAL"]},
            {"field": "need_to_know", "op": "subset_of", "value": ["PROJ_ALPHA"]},
            {"field": "need_to_know", "op": "subset_of", "value": []},
            {"field": "need_to_know", "op": "eq", "value": []},
            {"and": [{"field": "classification_level", "op": "lte", "value": 0},
                     {"field": "department", "op": "in", "value": ["DEFENSE"]}]},
            {"or": [{"field": "department", "op": "eq", "value": "DEFENSE"},
                    {"field": "department", "op": "eq", "value": "HEALTH"}]},
        ]
        for ast in cases:
            got = set(self.backend.scroll_ids(self.client, self.COLLECTION, self.backend.translate(ast)))
            want = set(filter_ids(ast, self.chunks))
            self.assertEqual(got, want, ast_to_json(ast))


if __name__ == "__main__":
    unittest.main()
