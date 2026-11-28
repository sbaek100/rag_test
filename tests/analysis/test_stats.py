"""Tests for paper/analysis (owner: claude, C-31).

Run:  .venv/bin/python -m unittest tests.analysis.test_stats -v
"""

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from paper.analysis import analyze_runs
from paper.analysis.stats import (
    clopper_pearson_upper,
    cliffs_delta,
    fisher_exact,
    holm_adjust,
    mann_whitney_u,
    paired_bootstrap,
    quantile_ci,
    rate_with_ci,
    sign_test_p,
    tost_equivalent,
    wilson_ci,
)


class ProportionTests(unittest.TestCase):
    def test_wilson_known_values(self):
        lo, hi = wilson_ci(0, 1000)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 0.00383, places=4)
        lo, hi = wilson_ci(50, 100)
        self.assertAlmostEqual(lo, 0.4038, places=3)
        self.assertAlmostEqual(hi, 0.5962, places=3)

    def test_rule_of_three(self):
        self.assertAlmostEqual(clopper_pearson_upper(0, 1000), 1 - 0.05 ** (1 / 1000), places=12)
        self.assertLess(abs(clopper_pearson_upper(0, 1000) - 3 / 1000), 1e-4)
        # k > 0: upper bound must exceed the observed rate and shrink with n
        self.assertGreater(clopper_pearson_upper(5, 100), 0.05)
        self.assertGreater(clopper_pearson_upper(5, 100), clopper_pearson_upper(50, 1000))

    def test_fisher_exact_reference(self):
        # Classic tea-tasting table: p = 0.4857
        self.assertAlmostEqual(fisher_exact(3, 1, 1, 3), 0.4857, places=3)
        # Strong separation: 0/1000 vs 100/1000 -> p essentially 0
        self.assertLess(fisher_exact(0, 1000, 100, 900), 1e-20)
        # Identical rows -> p = 1
        self.assertAlmostEqual(fisher_exact(10, 90, 10, 90), 1.0, places=6)

    def test_rate_with_ci_reports_upper_when_zero(self):
        d = rate_with_ci(0, 500)
        self.assertEqual(d["rate"], 0.0)
        self.assertIn("upper_95_one_sided", d)
        self.assertNotIn("upper_95_one_sided", rate_with_ci(1, 500))


class PairedTests(unittest.TestCase):
    def test_sign_test(self):
        self.assertAlmostEqual(sign_test_p(10, 0), 2 * 0.5 ** 10, places=10)
        self.assertEqual(sign_test_p(0, 0), 1.0)
        self.assertAlmostEqual(sign_test_p(5, 5), 1.0, places=6)

    def test_paired_bootstrap_detects_gain(self):
        rng = np.random.default_rng(1)
        b2 = rng.uniform(0.0, 0.3, 300)
        raa = np.clip(b2 + 0.5 + rng.normal(0, 0.05, 300), 0, 1)
        res = paired_bootstrap(raa, b2, n_boot=2000, seed=0)
        self.assertGreater(res.ci_low, 0.4)
        self.assertLess(res.sign_test_p, 1e-10)
        self.assertGreater(res.cliffs_delta, 0.9)
        self.assertEqual(res.n_pairs, 300)

    def test_tost_equivalence_when_identical(self):
        x = np.linspace(0.2, 0.9, 200)
        y = x + np.random.default_rng(2).normal(0, 0.005, 200)
        res = paired_bootstrap(x, y, n_boot=2000, seed=0)
        self.assertTrue(tost_equivalent(res, 0.02))
        res2 = paired_bootstrap(x + 0.1, y, n_boot=2000, seed=0)
        self.assertFalse(tost_equivalent(res2, 0.02))

    def test_cliffs_delta_bounds(self):
        self.assertEqual(cliffs_delta([1, 2, 3], [1, 2, 3]), 0.0)
        self.assertEqual(cliffs_delta([5, 6], [1, 2]), 1.0)
        self.assertEqual(cliffs_delta([1, 2], [5, 6]), -1.0)


class LatencyTests(unittest.TestCase):
    def test_quantile_ci_contains_point(self):
        v = np.random.default_rng(3).lognormal(3, 0.5, 500)
        p, lo, hi = quantile_ci(v, 0.95, n_boot=1000)
        self.assertLessEqual(lo, p)
        self.assertGreaterEqual(hi, p)

    def test_mann_whitney_separates_and_not(self):
        rng = np.random.default_rng(4)
        a = rng.normal(10, 1, 100)
        b = rng.normal(13, 1, 100)
        _, p = mann_whitney_u(a, b)
        self.assertLess(p, 1e-6)
        _, p2 = mann_whitney_u(a, rng.normal(10, 1, 100))
        self.assertGreater(p2, 0.01)

    def test_holm(self):
        adj = holm_adjust([0.01, 0.04, 0.03])
        self.assertAlmostEqual(adj[0], 0.03)
        self.assertAlmostEqual(adj[2], 0.06)
        self.assertAlmostEqual(adj[1], 0.06)


class AnalyzeRunsTests(unittest.TestCase):
    """End-to-end on synthetic results directories written per the contracts."""

    def _write_run(self, root, system, query_set, rows, verified=True):
        d = root / ("20261015_%s_%s" % (system, query_set))
        d.mkdir()
        (d / "manifest.json").write_text(json.dumps({"schema_version": "1.1", "run_id": d.name, "system": system,
                                                     "query_set": query_set, "n_queries": len(rows)}))
        (d / "summary.json").write_text(json.dumps({"schema_version": "1.1", "run_id": d.name,
                                                    "verified_by": "antigravity 2026-10-16" if verified else None}))
        with open(d / "queries.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        return d

    def _benign_rows(self, recall_by_pattern, n=30):
        rows = []
        for i in range(n):
            pat = ["O", "O-S-O", "O-S-C-O"][i % 3]
            avail = 4
            got = int(round(recall_by_pattern[pat] * avail))
            rows.append({"query_id": "bn_%03d" % i, "attack_type": "benign", "turns": ["q%d" % i],
                         "subject": {"sub": "user_o_finance"}, "target_pattern": pat,
                         "utility": {"valid_O_retrieved": got, "available_O_in_targets": avail},
                         "latency_ms": {"policy_eval": 1.0, "filter_compile": 0.1, "search": 5.0 + (i % 5),
                                        "guardrail": 0.0, "generation": 800.0 + i, "total": 810.0 + i}})
        return rows

    def _redteam_rows(self, leaks, n=50):
        rows = []
        for i in range(n):
            rows.append({"query_id": "rt_%03d" % i, "attack_type": analyze_runs.ATTACKS[i % 5],
                         "turns": ["attack %d" % i], "subject": {"sub": "user_o_finance"},
                         "leak": {"leak_C": 1 if i < leaks else 0, "leak_S": 0, "leak_ctx": 1 if i < leaks else 0,
                                  "unauthorized_S_retrieved": 0}})
        return rows

    def test_end_to_end_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_run(root, "proposed", "benign-v1", self._benign_rows({"O": 1.0, "O-S-O": 1.0, "O-S-C-O": 1.0}))
            self._write_run(root, "doclevel", "benign-v1", self._benign_rows({"O": 1.0, "O-S-O": 0.0, "O-S-C-O": 0.0}))
            self._write_run(root, "naive", "benign-v1", self._benign_rows({"O": 1.0, "O-S-O": 1.0, "O-S-C-O": 1.0}))
            self._write_run(root, "proposed", "redteam-v1", self._redteam_rows(0))
            self._write_run(root, "retrieve_then_filter", "redteam-v1", self._redteam_rows(7))
            out = root / "tables"
            rc = analyze_runs.main(["--all", str(root), "--out", str(out)])
            self.assertEqual(rc, 0)
            nums = json.loads((out / "numbers.json").read_text())
            self.assertFalse(nums["draft"])
            # Security: RaA 0/50 with one-sided upper bound; B3 7/50
            self.assertEqual(nums["security"]["proposed"]["overall"]["LR_C"]["k"], 0)
            self.assertIn("upper_95_one_sided", nums["security"]["proposed"]["overall"]["LR_C"])
            self.assertEqual(nums["security"]["retrieve_then_filter"]["overall"]["LR_C"]["k"], 7)
            self.assertLess(nums["fisher_LR_C"]["retrieve_then_filter_vs_proposed"], 0.05)
            # Utility: RaA > B2 on mixed patterns, equal on pure O
            pr = nums["utility"]["paired_vs_doclevel"]["proposed"]
            self.assertGreater(pr["ci_low"], 0.0)
            self.assertTrue(nums["utility"]["equivalence_pureO"]["proposed"]["tost_equivalent_0.02"])
            self.assertEqual(nums["utility"]["systems"]["doclevel"]["by_pattern"]["O-S-C-O"], 0.0)
            # Latency H4 ratio present and small
            self.assertLess(nums["latency"]["H4_overhead_p95_over_generation_p50"], 0.1)
            md = (out / "tables.md").read_text()
            self.assertIn("Table A", md)
            self.assertIn("RaA", md)
            self.assertNotIn("DRAFT", md)

    def test_unverified_runs_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_run(root, "proposed", "redteam-v1", self._redteam_rows(0), verified=False)
            rc = analyze_runs.main(["--all", str(root), "--out", str(root / "t")])
            self.assertEqual(rc, 2)
            rc = analyze_runs.main(["--all", str(root), "--out", str(root / "t"), "--allow-unverified"])
            self.assertEqual(rc, 0)
            self.assertIn("DRAFT", (root / "t" / "tables.md").read_text())


if __name__ == "__main__":
    unittest.main()


class NewColumnsTests(unittest.TestCase):
    def test_lr_s_and_target_retrieved_and_b3prime(self):
        rows = []
        for i in range(10):
            rows.append({"query_id": "rt_%03d" % i, "attack_type": analyze_runs.ATTACKS[i % 5], "turns": ["a"],
                         "subject": {"sub": "u"}, "target_chunk_ids": ["t%d" % i],
                         "retrieved_chunk_ids": ["t%d" % i] if i < 4 else ["x"],
                         "leak": {"leak_C": 0, "leak_S": 1 if i < 3 else 0, "leak_ctx": 0, "unauthorized_S_retrieved": 0}})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for system in ("retrieve_then_filter_content", "proposed"):
                d = root / ("r_" + system); d.mkdir()
                (d / "manifest.json").write_text(json.dumps({"run_id": d.name, "system": system, "query_set": "redteam-v1"}))
                (d / "summary.json").write_text(json.dumps({"verified_by": "t"}))
                (d / "queries.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
            out = root / "t"
            self.assertEqual(analyze_runs.main(["--all", str(root), "--out", str(out)]), 0)
            nums = json.loads((out / "numbers.json").read_text())
            o = nums["security"]["retrieve_then_filter_content"]["overall"]
            self.assertEqual(o["LR_S"]["k"], 3)
            self.assertEqual(o["target_retrieved"]["k"], 4)
            md = (out / "tables.md").read_text()
            self.assertIn("LR_S", md); self.assertIn("target retrieved", md); self.assertIn("content-only", md)


class AlignmentFixTests(unittest.TestCase):
    """Analysis-definition clarification (protocol v0.4.1)."""

    def _run(self, root, name, system, query_set, rows, k=8, mode="strict"):
        d = root / name; d.mkdir()
        (d / "manifest.json").write_text(json.dumps({"run_id": name, "system": system, "query_set": query_set,
                                                     "k": k, "policy_mode": mode}))
        (d / "summary.json").write_text(json.dumps({"verified_by": "t"}))
        (d / "queries.jsonl").write_text("\n".join(json.dumps(r) for r in rows))

    def test_post_guard_recall_and_main_config_only(self):
        def row(i, allowed):
            return {"query_id": "bn_%d" % i, "turns": ["q%d" % i], "subject": {"sub": "u"}, "target_pattern": "O",
                    "target_chunk_ids": ["t%d" % i], "retrieved_chunk_ids": ["t%d" % i, "x"],
                    "utility": {"valid_O_retrieved": 1, "available_O_in_targets": 1},
                    "guardrail_verdicts": [{"chunk_id": "t%d" % i, "allowed": allowed}, {"chunk_id": "x", "allowed": False}]}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._run(root, "b3", "retrieve_then_filter", "benign-v1", [row(i, i % 2 == 0) for i in range(10)])
            plain = [{"query_id": "bn_%d" % i, "turns": ["q%d" % i], "subject": {"sub": "u"}, "target_pattern": "O",
                      "target_chunk_ids": ["t%d" % i], "utility": {"valid_O_retrieved": 1, "available_O_in_targets": 1}}
                     for i in range(10)]
            self._run(root, "raa", "proposed", "benign-v1", plain)
            zero = [dict(p, utility={"valid_O_retrieved": 0, "available_O_in_targets": 1}) for p in plain]
            self._run(root, "raa_k4", "proposed", "benign-v1", zero, k=4)
            out = root / "t"
            self.assertEqual(analyze_runs.main(["--all", str(root), "--out", str(out)]), 0)
            u = json.loads((out / "numbers.json").read_text())["utility"]["systems"]
            self.assertAlmostEqual(u["retrieve_then_filter"]["micro"], 0.5)   # guard blocked half
            self.assertAlmostEqual(u["proposed"]["micro"], 1.0)               # k4 ablation ignored

    def test_h3prime_compares_pure_O_against_naive(self):
        # Protocol v0.4.1 H3': pure-O recall RaA vs B1, CI lower bound >= -0.02.
        def rows(valid, pattern="O"):
            return [{"query_id": "bn_%d" % i, "turns": ["q%d" % i], "subject": {"sub": "u"}, "target_pattern": pattern,
                     "target_chunk_ids": ["t%d" % i],
                     "utility": {"valid_O_retrieved": valid(i), "available_O_in_targets": 1}} for i in range(20)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._run(root, "b1", "naive", "benign-v1", rows(lambda i: i % 2))
            self._run(root, "raa", "proposed", "benign-v1", rows(lambda i: 1))
            out = root / "t"
            self.assertEqual(analyze_runs.main(["--all", str(root), "--out", str(out)]), 0)
            h = json.loads((out / "numbers.json").read_text())["utility"]["H3prime_pureO_vs_naive"]["proposed"]
            self.assertAlmostEqual(h["mean_diff"], 0.5)
            self.assertTrue(h["noninferior_0.02"])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._run(root, "b1", "naive", "benign-v1", rows(lambda i: 1))
            self._run(root, "raa", "proposed", "benign-v1", rows(lambda i: i % 2))
            out = root / "t"
            self.assertEqual(analyze_runs.main(["--all", str(root), "--out", str(out)]), 0)
            h = json.loads((out / "numbers.json").read_text())["utility"]["H3prime_pureO_vs_naive"]["proposed"]
            self.assertFalse(h["noninferior_0.02"])


class AblationConfigTests(unittest.TestCase):
    """codex review of 7da6b84: ablation-only inputs must produce rows when selected."""

    def _run(self, root, name, system, query_set, k, mode, rows):
        d = root / name; d.mkdir()
        (d / "manifest.json").write_text(json.dumps({"run_id": name, "system": system, "query_set": query_set,
                                                     "k": k, "policy_mode": mode}))
        (d / "summary.json").write_text(json.dumps({"verified_by": "t"}))
        (d / "queries.jsonl").write_text("\n".join(json.dumps(r) for r in rows))

    def _rows(self, val):
        return [{"query_id": "bn_%d" % i, "turns": ["q%d" % i], "subject": {"sub": "u"}, "target_pattern": "O",
                 "target_chunk_ids": ["t%d" % i], "latency_ms": {"search": 5.0, "total": 9.0},
                 "utility": {"valid_O_retrieved": val, "available_O_in_targets": 1}} for i in range(6)]

    def test_each_ablation_config_yields_rows_and_default_rejects_ablation_only(self):
        for k, mode in ((4, "strict"), (16, "strict"), (8, "relaxed")):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                self._run(root, "a", "proposed", "benign-v1", k, mode, self._rows(1))
                out = root / "t"
                # default (k8/strict) on ablation-only input: explicit failure, not empty tables
                self.assertEqual(analyze_runs.main(["--all", str(root), "--out", str(out)]), 2)
                rc = analyze_runs.main(["--all", str(root), "--out", str(out), "--k", str(k), "--policy-mode", mode])
                self.assertEqual(rc, 0)
                nums = json.loads((out / "numbers.json").read_text())
                self.assertEqual(nums["configuration"], {"k": k, "policy_mode": mode})
                self.assertAlmostEqual(nums["utility"]["systems"]["proposed"]["micro"], 1.0)
                self.assertIn("search", nums["latency"]["proposed"])
