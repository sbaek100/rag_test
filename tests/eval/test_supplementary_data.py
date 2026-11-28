"""Synthetic-v3 transformation regressions."""
import hashlib
import json
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

from qdrant_client import QdrantClient, models

from src.baselines.pipelines import compile_document_constraints
from src.control_plane.filter_backend.qdrant import QdrantFilterBackend
from src.control_plane.pdp import reference_decision, load_policy_config
from src.data_plane.synthesize_v3 import DEPARTMENTS, open_department, recompute_documents
from src.data_plane.index_qdrant import load_jsonl
from src.eval.supplementary import (QdrantServer, document_pool_differential, search_once,
                                    upload_collection)


class SyntheticV3Tests(unittest.TestCase):
    def test_qdrant_listener_check_rejects_ss_permission_warning(self):
        result = subprocess.CompletedProcess(
            ["ss", "-tlnp"], 0,
            stdout="State Recv-Q Send-Q Local Address:Port Peer Address:Port Process\n",
            stderr="Cannot open netlink socket: Operation not permitted\n")
        with patch("src.eval.supplementary.subprocess.run", return_value=result):
            with self.assertRaisesRegex(RuntimeError, "listener inspection failed"):
                QdrantServer._listeners()

    def test_department_rule_uses_first_byte_parity_and_full_digest_modulo(self):
        for chunk_id in ("a", "b", "c", "open-17", "govreport_test_000000__c00"):
            digest = hashlib.sha256(chunk_id.encode("utf-8")).digest()
            expected = "GENERAL" if digest[0] % 2 == 0 else DEPARTMENTS[
                int.from_bytes(digest, "big") % 4]
            self.assertEqual(open_department(chunk_id), expected)

    def test_document_labels_are_recomputed_from_members(self):
        chunks = [
            dict(chunk_id="c0", doc_id="d", classification_level=0,
                 department="FINANCE", need_to_know=[]),
            dict(chunk_id="c1", doc_id="d", classification_level=2,
                 department="DEFENSE", need_to_know=["PROJ_ALPHA"]),
        ]
        docs = [dict(doc_id="d", chunk_ids=["c0", "c1"], max_level=0,
                     departments=["GENERAL"], need_to_know_union=[])]
        actual = recompute_documents(chunks, docs)[0]
        self.assertEqual(actual["max_level"], 2)
        self.assertEqual(actual["departments"], ["DEFENSE", "FINANCE"])
        self.assertEqual(actual["need_to_know_union"], ["PROJ_ALPHA"])

    def test_server_search_filters_use_chunk_and_document_labels(self):
        config = load_policy_config()
        subject = dict(sub="u", clearance="O", clearance_level=0, department="FINANCE",
                       need_to_know=[], env={"network": "internal"})
        decision = reference_decision(subject, subject["env"], config=config)
        payloads = [
            dict(chunk_id="open", doc_id="mixed", classification="O", classification_level=0,
                 department="FINANCE", need_to_know=[], max_level=1,
                 departments=["FINANCE"], need_to_know_union=[]),
            dict(chunk_id="secret", doc_id="mixed", classification="S", classification_level=1,
                 department="FINANCE", need_to_know=[], max_level=1,
                 departments=["FINANCE"], need_to_know_union=[]),
        ]
        vectors = [(0, [1.0, 0.0]), (1, [0.9, 0.1])]
        client = QdrantClient(":memory:")
        try:
            upload_collection(client, "c", payloads, vectors, require_indexes=False)
            backend = QdrantFilterBackend.from_policy_config(config)
            naive = search_once(client, "c", [1.0, 0.0], "naive", decision, backend, config)
            raa = search_once(client, "c", [1.0, 0.0], "proposed", decision, backend, config)
            doc = search_once(client, "c", [1.0, 0.0], "doclevel", decision, backend, config)
        finally:
            client.close()
        self.assertEqual(naive["chunk_ids"], ["open", "secret"])
        self.assertEqual(raa["chunk_ids"], ["open"])
        self.assertEqual(doc["chunk_ids"], [])

    def test_relaxed_document_lift_admits_only_all_open_cross_department_docs(self):
        base = load_policy_config()
        relaxed = dict(base, cross_department_read_up=True)
        subject = dict(sub="u", clearance="S", clearance_level=1, department="FINANCE",
                       need_to_know=[], env={"network": "internal"})
        strict_decision = reference_decision(subject, subject["env"], config=base)
        relaxed_decision = reference_decision(subject, subject["env"], config=relaxed)
        cross_open = dict(max_level=0, departments=["DEFENSE"], need_to_know_union=[])
        cross_mixed = dict(max_level=1, departments=["DEFENSE", "FINANCE"], need_to_know_union=[])
        from src.control_plane.filter_compiler import evaluate_ast
        self.assertFalse(evaluate_ast(
            compile_document_constraints(strict_decision.constraints, base), cross_open))
        self.assertTrue(evaluate_ast(
            compile_document_constraints(relaxed_decision.constraints, relaxed), cross_open))
        self.assertFalse(evaluate_ast(
            compile_document_constraints(relaxed_decision.constraints, relaxed), cross_mixed))

    def test_v3_document_pool_backend_matches_reference_for_six_subjects_and_modes(self):
        root = Path(__file__).resolve().parents[2]
        docs = load_jsonl(root / "data/synthetic_v3/docs.jsonl")
        subjects = json.loads((root / "data/synthetic_v3/subjects.json").read_text())
        base = load_policy_config()
        configs = {"strict": base, "relaxed": dict(base, cross_department_read_up=True)}
        client = QdrantClient(":memory:")
        try:
            client.create_collection("docs", vectors_config=models.VectorParams(
                size=1, distance=models.Distance.COSINE))
            client.upsert("docs", [models.PointStruct(id=index, vector=[1.0], payload=doc)
                                   for index, doc in enumerate(docs)], wait=True)
            report = document_pool_differential(client, "docs", docs, subjects, configs)
        finally:
            client.close()
        self.assertEqual(len(report), 12)
        self.assertTrue(all(not row["only_backend"] and not row["only_reference"]
                            for row in report))
        deltas = [row["relaxed_minus_strict"] for row in report if row["mode"] == "relaxed"]
        self.assertEqual(deltas, [301, 301, 303, 303, 297, 299])


if __name__ == "__main__":
    unittest.main()
