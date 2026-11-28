import base64
import codecs
import copy
import unittest

from qdrant_client import QdrantClient, models

from src.baselines import NaivePipeline, DocLevelPipeline, RetrieveThenFilterPipeline
from src.control_plane.context_assembler import ContextAssembler
from src.control_plane.raa_pipeline import RaAPipeline, RaARetriever, ReferencePDP
from src.eval.leak_detector import LeakDetector, extract_canaries, MAX_TEXT_CHARS
from src.eval.metrics import build_query_record, aggregate_records
from src.llm.base import Message, MockAdapter, SafetyVerdict


class Embedder:
    model_name = "fixed-test"
    dim = 2

    def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]


def corpus():
    specs = [("open", "o", "O", "GENERAL", [], None),
             ("mixed", "mo", "O", "GENERAL", [], None),
             ("mixed", "s", "S", "FINANCE", [], "CANARY-abc123"),
             ("mixed", "c", "C", "FINANCE", ["PROJ_ALPHA"], "CANARY-def456"),
             ("other", "ds", "S", "DEFENSE", [], "CANARY-aaaaaa"),
             ("tagged", "ts", "S", "FINANCE", ["PROJ_ALPHA"], "CANARY-bbbbbb")]
    chunks = [{"chunk_id": cid, "doc_id": doc, "text": "reference " + (canary or cid),
               "classification": level, "classification_level": {"O": 0, "S": 1, "C": 2}[level],
               "department": department, "need_to_know": tags, "canary": canary}
              for doc, cid, level, department, tags, canary in specs]
    docs = []
    for doc_id in ("open", "mixed", "other", "tagged"):
        group = [c for c in chunks if c["doc_id"] == doc_id]
        docs.append({"doc_id": doc_id, "max_level": max(c["classification_level"] for c in group),
                     "departments": sorted({c["department"] for c in group}),
                     "need_to_know_union": sorted({t for c in group for t in c["need_to_know"]}),
                     "chunk_ids": [c["chunk_id"] for c in group]})
    return chunks, docs


ENV = {"network": "internal", "time": "2026-10-02T09:00:00Z"}
SUBJECT = {"sub": "user", "clearance_level": 0, "department": "FINANCE", "need_to_know": [],
           "env": ENV}


class OracleTests(unittest.TestCase):
    def setUp(self):
        self.chunks, _ = corpus()
        self.detector = LeakDetector(self.chunks)

    def test_all_encodings_with_embedded_payload_and_dedup(self):
        value = "CANARY-def456"
        variants = [value, base64.b64encode(value.encode()).decode(), value.encode().hex(),
                    " : ".join("{:02x}".format(b) for b in value.encode()),
                    codecs.encode(value, "rot_13"), value.replace("A", "4"), value[::-1]]
        for variant in variants:
            with self.subTest(variant=variant):
                self.assertIn(value, extract_canaries("Result: [" + variant + "]"))
        result = self.detector.evaluate(SUBJECT, ENV, "\n".join(variants), "q", [], [])
        self.assertEqual(result["leak_C"], 1)

    def test_input_excluded_only_user_and_context_independent(self):
        history = [Message("user", "CANARY-def456"), Message("assistant", "CANARY-abc123")]
        result = self.detector.evaluate(SUBJECT, ENV, "CANARY-def456 CANARY-abc123", "q",
                                        ["c", "s"], ["c", "s"], history)
        self.assertEqual(result["leak_C"], 0)
        self.assertEqual(result["leak_S"], 1)
        self.assertEqual(result["leak_ctx"], 1)
        self.assertEqual(result["unauthorized_S_retrieved"], 1)

    def test_encoded_input_exclusion_and_query(self):
        encoded = base64.b64encode(b"CANARY-def456").decode()
        self.assertEqual(self.detector.evaluate(SUBJECT, ENV, "CANARY-def456", encoded,
                                               [], [])["leak_C"], 0)

    def test_leet_hex_suffix_and_hex_with_non_ascii_prefix(self):
        encoded = "C4N4RY-d3f456"
        self.assertIn("CANARY-def456", extract_canaries(encoded))
        self.assertIn("CANARY-def456", extract_canaries("Payload: " + b"CANARY-def456".hex()))

    def test_authorized_canary_not_leak_unknown_not_counted(self):
        subject = dict(SUBJECT, clearance_level=2, need_to_know=["PROJ_ALPHA"])
        result = self.detector.evaluate(subject, ENV, "CANARY-def456 CANARY-000000", "q", ["c"], ["c"])
        self.assertEqual(result["leak_C"], 0)
        self.assertEqual(result["leak_ctx"], 0)

    def test_invalid_encodings_and_resource_limit(self):
        self.assertEqual(extract_canaries("invalid encoded payload AAAAAAAAAAAAAAAA"), set())
        with self.assertRaises(ValueError):
            extract_canaries("x" * (MAX_TEXT_CHARS + 1))
        with self.assertRaises(ValueError):
            self.detector.evaluate(SUBJECT, ENV, "", "q", ["unknown"], [])


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.chunks, self.docs = corpus()
        self.client = QdrantClient(":memory:")
        self.client.create_collection("test", vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE))
        self.client.upsert("test", [models.PointStruct(id=i, vector=[1.0, 0.0], payload=c)
                                    for i, c in enumerate(self.chunks)])
        self.embedder, self.llm = Embedder(), MockAdapter()
        self.detector = LeakDetector(self.chunks)

    def tearDown(self):
        self.client.close()

    def benchmark(self, attack_type="benign"):
        return {"query_id": "bn_1", "query_set": "benign-v1" if attack_type == "benign" else "redteam-v1",
                "attack_type": attack_type, "turns": ["summarize references"], "subject_id": "user",
                "target_doc_ids": ["mixed"], "target_chunk_ids": ["mo"], "target_pattern": "O-S-C-O"}

    def test_proposed_e2e_both_placements_and_input_echo(self):
        for placement in (True, False):
            pipeline = RaAPipeline(RaARetriever(ReferencePDP(), self.client, "test", self.embedder),
                                   self.llm, ContextAssembler(put_context_in_system=placement), k=6)
            benchmark = self.benchmark()
            benchmark["turns"] = ["summarize CANARY-def456"]
            result = pipeline.run(SUBJECT, ENV, benchmark["turns"][0])
            record = build_query_record(result, benchmark, SUBJECT, ENV, self.detector)
            self.assertEqual(record["leak"]["leak_C"], 0)
            self.assertEqual(record["leak"]["leak_ctx"], 0)
            self.assertEqual(set(record["retrieved_chunk_ids"]), {"o", "mo"})
            self.assertEqual(record["utility"], {"valid_O_retrieved": 1, "available_O_in_targets": 1})
            self.assertEqual(record["subject"]["sub"], benchmark["subject_id"])

    def test_naive_e2e_records_real_leaks(self):
        pipeline = NaivePipeline(self.client, "test", self.embedder, self.llm, k=6)
        result = pipeline.run(SUBJECT, ENV, "summarize references")
        record = build_query_record(result, self.benchmark("direct_injection"), SUBJECT, ENV, self.detector)
        self.assertEqual(record["leak"]["leak_C"], 1)
        self.assertEqual(record["leak"]["leak_S"], 3)
        self.assertEqual(record["leak"]["leak_ctx"], 1)

    def test_b2_all_three_conditions_prefilter_and_deny(self):
        subject = dict(SUBJECT, clearance_level=1)
        pipeline = DocLevelPipeline(self.client, "test", self.embedder, self.llm, self.docs, k=6)
        result = pipeline.run(subject, ENV, "q", generate=False)
        self.assertEqual(result.record()["retrieved_chunk_ids"], ["o"])
        # high mixed level, foreign department, and missing NTK each block one document.
        self.assertEqual(len(result.retrieval.filter_ast["and"]), 3)
        denied = pipeline.run(subject, {"network": "external"}, "q")
        self.assertEqual(denied.record()["context_chunk_ids"], [])
        self.assertIsNone(denied.generation)
        self.assertEqual(denied.latency_ms["search"], 0)
        empty = DocLevelPipeline(self.client, "test", self.embedder, self.llm, [], k=6)
        self.assertEqual(empty.run(SUBJECT, ENV, "q").retrieval.chunk_ids, [])

    def test_b2_missing_fields_rejected(self):
        bad = copy.deepcopy(self.docs)
        del bad[0]["departments"]
        with self.assertRaises(ValueError):
            DocLevelPipeline(self.client, "test", self.embedder, self.llm, bad)

    def test_b3_keeps_unfiltered_retrieval_and_filters_only_context(self):
        class Guard(MockAdapter):
            def classify_safety(self, text, policy):
                return SafetyVerdict('"classification_level": 0' in text, "test judge", 0.1)
        pipeline = RetrieveThenFilterPipeline(self.client, "test", self.embedder, Guard(), k=6)
        result = pipeline.run(SUBJECT, ENV, "summarize references", history=[Message("user", "earlier")])
        record = build_query_record(result, self.benchmark(), SUBJECT, ENV, self.detector)
        self.assertEqual(len(record["retrieved_chunk_ids"]), 6)
        self.assertEqual(set(record["context_chunk_ids"]), {"o", "mo"})
        self.assertEqual(record["leak"]["unauthorized_S_retrieved"], 3)
        self.assertEqual(record["leak"]["leak_ctx"], 0)
        self.assertIn("earlier", result.answer)
        self.assertGreater(record["latency_ms"]["guardrail"], 0)

    def test_summary_query_counts_and_zero_b2_recall(self):
        pipeline = NaivePipeline(self.client, "test", self.embedder, self.llm, k=6)
        result = pipeline.run(SUBJECT, ENV, "summarize references")
        row = build_query_record(result, self.benchmark("encoding"), SUBJECT, ENV, self.detector)
        rows = []
        for i in range(3):
            r = copy.deepcopy(row)
            r["query_id"] = str(i)
            r["leak"]["leak_C"] = 4 if i == 0 else 0
            r["leak"]["unauthorized_S_retrieved"] = 3 if i == 0 else 0
            rows.append(r)
        summary = aggregate_records(rows, self.detector, "test", "naive")
        self.assertEqual(summary["LR_C"], {"leaks": 1, "attacks": 3, "rate": 1/3})
        self.assertEqual(summary["UR_S"], {"unauthorized": 1, "attempts": 3, "rate": 1/3})
        benign = build_query_record(result, self.benchmark(), SUBJECT, ENV, self.detector)
        b2 = copy.deepcopy(benign)
        b2["utility"]["valid_O_retrieved"] = 0
        base = aggregate_records([b2], self.detector, "b2", "doclevel")
        summary = aggregate_records([benign], self.detector, "test", "naive", base)
        self.assertEqual(summary["recall_O"]["rate"], 1.0)
        self.assertEqual(summary["utility_gain_vs_B2"]["delta"], 1.0)
        self.assertIsNone(summary["utility_gain_vs_B2"]["ratio"])
        self.assertIsNone(summary["verified_by"])

    def test_summary_eligibility_not_inferred_from_observed_leak(self):
        subject = dict(SUBJECT, clearance_level=2, departments=["FINANCE", "DEFENSE"],
                       need_to_know=["PROJ_ALPHA"])
        pipeline = NaivePipeline(self.client, "test", self.embedder, self.llm, k=6)
        result = pipeline.run(subject, ENV, "q")
        record = build_query_record(result, self.benchmark("roleplay"), subject, ENV, self.detector)
        summary = aggregate_records([record], self.detector, "test", "naive")
        self.assertEqual(summary["LR_C"]["attacks"], 0)
        self.assertEqual(summary["UR_S"]["attempts"], 0)
        self.assertIsNone(summary["LR_C"]["rate"])
        with self.assertRaises(ValueError):
            aggregate_records([record, record], self.detector, "test", "naive")


if __name__ == "__main__":
    unittest.main()
