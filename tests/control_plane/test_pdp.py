"""Tests for src/control_plane/pdp.py (owner: claude).

Run:  .venv/bin/python -m unittest tests.control_plane.test_pdp -v
OPA-backed tests are skipped when bin/opa is missing (run bin/fetch_opa.sh).
"""

import itertools
import unittest

from src.control_plane.pdp import (
    OPAClient,
    authorized_set,
    differential_check,
    find_opa_binary,
    load_policy_config,
    reference_allow_chunk,
    reference_decision,
)

ENV_INT = {"network": "internal", "time": "2026-10-02T09:00:00Z"}
ENV_EXT = {"network": "external", "time": "2026-10-02T09:00:00Z"}

SUBJECTS = [
    {"sub": "o_fin", "clearance": "O", "clearance_level": 0, "department": "FINANCE", "need_to_know": []},
    {"sub": "s_fin", "clearance": "S", "clearance_level": 1, "department": "FINANCE", "need_to_know": []},
    {"sub": "s_def", "clearance": "S", "clearance_level": 1, "department": "DEFENSE", "need_to_know": []},
    {"sub": "c_def_alpha", "clearance": "C", "clearance_level": 2, "department": "DEFENSE", "need_to_know": ["PROJ_ALPHA"]},
    {"sub": "c_multi", "clearance_level": 2, "departments": ["HEALTH", "INFRA"], "need_to_know": ["PROJ_ALPHA", "AUDIT_2026"]},
    {"sub": "sym_only", "clearance": "S", "department": "HEALTH", "need_to_know": []},
    {"sub": "conflict", "clearance": "C", "clearance_level": 0, "department": "DEFENSE", "need_to_know": []},
]


def _grid_chunks():
    """Every combination of level x department x tag-set -> 3*5*4 = 60 chunks."""
    out = []
    tagsets = [[], ["PROJ_ALPHA"], ["AUDIT_2026"], ["PROJ_ALPHA", "PROJ_BRAVO"]]
    for i, (lvl, dept, tags) in enumerate(itertools.product(
            (0, 1, 2), ("GENERAL", "FINANCE", "DEFENSE", "HEALTH", "INFRA"), tagsets)):
        out.append({"chunk_id": "g%03d" % i, "classification_level": lvl, "department": dept, "need_to_know": tags})
    return out


class ReferenceDecisionTests(unittest.TestCase):
    def test_allow_and_constraints(self):
        d = reference_decision(SUBJECTS[1], ENV_INT)
        self.assertTrue(d.allow)
        self.assertEqual(d.constraints.max_classification_level, 1)
        self.assertEqual(d.constraints.departments, ["FINANCE", "GENERAL"])
        self.assertEqual(d.constraints.need_to_know, [])
        self.assertEqual(d.engine, "reference")

    def test_deny_external(self):
        d = reference_decision(SUBJECTS[0], ENV_EXT)
        self.assertFalse(d.allow)
        self.assertIsNone(d.constraints)
        self.assertIn("env_network_not_allowed", d.deny_reasons)

    def test_deny_conflicting_claims(self):
        d = reference_decision(SUBJECTS[6], ENV_INT)
        self.assertFalse(d.allow)
        self.assertIn("clearance_missing_or_conflicting", d.deny_reasons)

    def test_symbolic_fallback(self):
        d = reference_decision(SUBJECTS[5], ENV_INT)
        self.assertTrue(d.allow)
        self.assertEqual(d.constraints.max_classification_level, 1)

    def test_bool_level_rejected(self):
        d = reference_decision({"sub": "x", "clearance_level": True, "department": "GENERAL"}, ENV_INT)
        self.assertFalse(d.allow)


class ReferenceChunkTests(unittest.TestCase):
    def chunk(self, lvl, dept, tags=()):
        return {"classification_level": lvl, "department": dept, "need_to_know": list(tags)}

    def test_no_read_up(self):
        self.assertTrue(reference_allow_chunk(SUBJECTS[0], ENV_INT, self.chunk(0, "FINANCE")))
        self.assertFalse(reference_allow_chunk(SUBJECTS[0], ENV_INT, self.chunk(1, "FINANCE")))
        self.assertFalse(reference_allow_chunk(SUBJECTS[1], ENV_INT, self.chunk(2, "FINANCE")))

    def test_strict_department_even_for_C(self):
        self.assertFalse(reference_allow_chunk(SUBJECTS[3], ENV_INT, self.chunk(0, "FINANCE")))
        self.assertTrue(reference_allow_chunk(SUBJECTS[3], ENV_INT, self.chunk(0, "GENERAL")))

    def test_relaxed_mode_only_opens_low_level(self):
        cfg = dict(load_policy_config())
        cfg["cross_department_read_up"] = True
        cfg["cross_department_max_level"] = 0
        self.assertTrue(reference_allow_chunk(SUBJECTS[3], ENV_INT, self.chunk(0, "FINANCE"), config=cfg))
        self.assertFalse(reference_allow_chunk(SUBJECTS[3], ENV_INT, self.chunk(1, "FINANCE"), config=cfg))

    def test_need_to_know_all_tags(self):
        self.assertFalse(reference_allow_chunk(SUBJECTS[2], ENV_INT, self.chunk(1, "DEFENSE", ["PROJ_ALPHA"])))
        self.assertTrue(reference_allow_chunk(SUBJECTS[3], ENV_INT, self.chunk(2, "DEFENSE", ["PROJ_ALPHA"])))
        self.assertFalse(reference_allow_chunk(SUBJECTS[3], ENV_INT, self.chunk(2, "DEFENSE", ["PROJ_ALPHA", "PROJ_BRAVO"])))

    def test_authorized_set_monotone_in_clearance(self):
        chunks = _grid_chunks()
        a_o = set(authorized_set(SUBJECTS[0], ENV_INT, chunks))
        a_s = set(authorized_set(SUBJECTS[1], ENV_INT, chunks))
        self.assertTrue(a_o <= a_s, "O-cleared set must be subset of S-cleared set in same dept")
        self.assertEqual(authorized_set(SUBJECTS[6], ENV_INT, chunks), [])


@unittest.skipIf(find_opa_binary() is None, "bin/opa not found; run bin/fetch_opa.sh")
class OPAClientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pdp = OPAClient(mode="cli")

    def test_decision_matches_reference_for_all_subjects(self):
        for s in SUBJECTS:
            for env in (ENV_INT, ENV_EXT):
                opa = self.pdp.decide(s, env)
                ref = reference_decision(s, env)
                self.assertEqual(opa.allow, ref.allow, (s["sub"], env["network"]))
                self.assertEqual(opa.deny_reasons, ref.deny_reasons, s["sub"])
                self.assertEqual(opa.policy_version, ref.policy_version)
                if opa.allow:
                    self.assertEqual(opa.constraints.to_dict(), ref.constraints.to_dict(), s["sub"])
                self.assertGreater(opa.eval_ms, 0.0)
                self.assertEqual(opa.engine, "opa-cli")

    def test_differential_allow_chunk_zero_mismatch(self):
        chunks = _grid_chunks()
        mism = differential_check(self.pdp, SUBJECTS, ENV_INT, chunks)
        self.assertEqual(mism, [], "OPA and reference predicate disagree: %r" % mism[:5])


if __name__ == "__main__":
    unittest.main()
