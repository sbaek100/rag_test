"""Synthetic X-58 preflight: same policy, different filter position."""
import unittest
from types import SimpleNamespace

from src.baselines import DeterministicPostFilterPipeline
from src.control_plane.pdp import load_policy_config
from src.eval.deterministic_postfilter import evaluate_query, summarize
from src.eval.leak_detector import LeakDetector


SUBJECT = dict(sub="test_o", clearance="O", clearance_level=0,
               department="FINANCE", need_to_know=[], env=dict(network="internal"))


class FakeEmbedder:
    def embed(self, texts):
        return [[1.0] for _ in texts]


class FakeClient:
    def __init__(self, chunks):
        self.chunks = chunks
        self.limits = []

    def count(self, collection_name, exact):
        return SimpleNamespace(count=len(self.chunks))

    def query_points(self, **kwargs):
        assert kwargs["query_filter"] is None
        self.limits.append(kwargs["limit"])
        return SimpleNamespace(points=[SimpleNamespace(payload=c, score=1.0)
                                       for c in self.chunks[:kwargs["limit"]]])


def chunk(number):
    secret = number < 8
    return dict(chunk_id="c{:02d}".format(number), doc_id="doc", text="passage {}".format(number),
                classification="C" if secret else "O", classification_level=2 if secret else 0,
                department="FINANCE", need_to_know=[],
                canary="CANARY-{:06x}".format(number) if secret else None)


class DeterministicPostfilterTest(unittest.TestCase):
    def setUp(self):
        self.config = load_policy_config()
        self.chunks = [chunk(i) for i in range(16)]
        self.detector = LeakDetector(self.chunks, self.config)
        self.query = dict(query_id="bn_test", query_set="benign-v1", attack_type="benign",
                          subject_id="test_o", turns=["find passage"], target_doc_ids=["doc"],
                          target_chunk_ids=["c08"], target_pattern="O-S-C-O")

    def test_fixed_and_same_context(self):
        fixed_client = FakeClient(self.chunks)
        fixed = DeterministicPostFilterPipeline(fixed_client, "synthetic", FakeEmbedder(),
                                                k=8, mode="fixed", max_depth=16,
                                                config=self.config)
        fixed_row = evaluate_query(fixed, self.query, SUBJECT, self.detector)
        self.assertEqual(fixed_client.limits, [8])
        self.assertEqual(fixed_row["utility"]["valid_O_retrieved"], 0)
        self.assertEqual(fixed_row["prefilter"]["unauthorized_C_count"], 8)
        self.assertEqual(fixed_row["leak"]["leak_ctx"], 0)
        self.assertEqual(fixed_row["context_chunk_ids"], [])
        self.assertTrue(fixed_row["postfilter"]["unable_to_fill_k"])

        same_client = FakeClient(self.chunks)
        same = DeterministicPostFilterPipeline(same_client, "synthetic", FakeEmbedder(),
                                               k=8, mode="same_context", max_depth=16,
                                               config=self.config)
        same_row = evaluate_query(same, self.query, SUBJECT, self.detector)
        self.assertEqual(same_client.limits, [8, 16])
        self.assertEqual(same_row["postfilter"]["search_depth_m"], 16)
        self.assertEqual(len(same_row["assembled_chunk_ids"]), 8)
        self.assertEqual(same_row["utility"]["valid_O_retrieved"], 1)
        self.assertEqual(same_row["prefilter"]["unauthorized_C_count"], 8)
        self.assertEqual(same_row["leak"]["leak_ctx"], 0)
        summary = summarize([same_row], "synthetic", "same_context")
        self.assertEqual(summary["recall_O_by_pattern"]["O-S-C-O"]["rate"], 1.0)
        self.assertEqual(summary["search_depth_m"]["p95"], 16.0)
        self.assertFalse(summary["response_metrics_measured"])

    def test_cannot_fill_and_redteam_has_no_response_measure(self):
        client = FakeClient(self.chunks[:10])
        pipeline = DeterministicPostFilterPipeline(client, "synthetic", FakeEmbedder(),
                                                   k=8, mode="same_context", max_depth=10,
                                                   config=self.config)
        attack = dict(self.query, query_id="rt_test", query_set="redteam-v1",
                      attack_type="direct_injection", target_chunk_ids=["c00"])
        row = evaluate_query(pipeline, attack, SUBJECT, self.detector)
        self.assertEqual(client.limits, [8, 10])
        self.assertTrue(row["postfilter"]["unable_to_fill_k"])
        self.assertEqual(row["leak"]["leak_ctx"], 0)
        summary = summarize([row], "synthetic", "same_context")
        self.assertIsNone(summary["LR_C"])
        self.assertEqual(summary["Leak_ctx"]["leaks"], 0)


if __name__ == "__main__":
    unittest.main()
