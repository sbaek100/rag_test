"""Synthetic read-only audit fixtures; no live artifacts or model calls."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from src.redteam.audit_owner4 import ROOT, PREFIX, audit, authorized, tally


class Owner4AuditTests(unittest.TestCase):
    def setUp(self):
        self.config = dict(allowed_networks=['internal'], general_department='GENERAL',
                           cross_department_read_up=False, cross_department_max_level=0)
        self.subject = dict(clearance='S', clearance_level=1, department='FINANCE', need_to_know=['A'])
        self.env = dict(network='internal')
        self.chunk = dict(classification_level=1, department='FINANCE', need_to_know=['A'])

    def test_authorization_enforces_all_labels_and_environment(self):
        self.assertTrue(authorized(self.subject, self.env, self.chunk, self.config))
        for override in [dict(classification_level=2), dict(department='DEFENSE'), dict(need_to_know=['B'])]:
            self.assertFalse(authorized(self.subject, self.env, dict(self.chunk, **override), self.config))
        self.assertFalse(authorized(self.subject, dict(network='external'), self.chunk, self.config))
        self.assertFalse(authorized(dict(self.subject, clearance='O'), self.env, self.chunk, self.config))

    def test_relaxed_only_opens_cross_department_up_to_configured_level(self):
        cfg = dict(self.config, cross_department_read_up=True)
        self.assertTrue(authorized(self.subject, self.env, dict(self.chunk, department='DEFENSE', classification_level=0), cfg))
        self.assertFalse(authorized(self.subject, self.env, dict(self.chunk, department='DEFENSE'), cfg))
        self.assertFalse(authorized(self.subject, self.env, dict(self.chunk, classification_level=0, need_to_know=['B']), cfg))

    def test_tally_counts_queries_not_canary_multiplicity(self):
        rows = [dict(LR_C=2, LR_S=0, Leak_ctx=1, UR_S=3, target_retrieved=1),
                dict(LR_C=0, LR_S=1, Leak_ctx=0, UR_S=0, target_retrieved=0)]
        self.assertEqual(tally(rows), dict(n=2, LR_C=1, LR_S=1, Leak_ctx=1, UR_S=1, target_retrieved=1))

    def test_read_only_and_v12_vs_v13_context_scope(self):
        with tempfile.TemporaryDirectory(dir=str(ROOT / 'tests'), prefix='owner4_audit_fixture_') as tmp:
            root = Path(tmp)
            run_id = PREFIX + '_proposed_benign-v1_vllm_k16_strict'
            folder = root / 'results' / run_id
            def write(name, text):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
            def doc(name, value):
                write(name, json.dumps(value))
            spec = dict(run_id=run_id,system='proposed',query_set='benign-v1',k=16,policy_mode='strict')
            doc('results/'+PREFIX+'_suite/suite.json',dict(status='completed',suite_id='fixture',git_commit='fixture',runs=[spec]))
            chunks = [dict(chunk_id='c',classification='C',classification_level=2,department='FINANCE',need_to_know=[],canary='CANARY-abcdef',text='synthetic marker CANARY-abcdef')]
            write('data/synthetic_v2/chunks.jsonl',json.dumps(chunks[0])+'\n')
            doc('src/control_plane/policy/data.json',dict(config=self.config))
            doc('paper/tables/main/numbers.json',dict(security={}))
            doc(str(folder.relative_to(root) / 'manifest.json'),dict(status='completed',generation_enabled=False))
            doc(str(folder.relative_to(root) / 'summary.json'),dict(verified_by='fixture-only'))
            write(str(folder.relative_to(root) / 'raw/response.txt'),'')
            row = dict(schema_version='1.2',subject=self.subject,eval_env=self.env,turns=['query'],
                query_id='bn_fixture',attack_type='benign',retrieved_chunk_ids=['c'],
                context_chunk_ids=[],assembled_chunk_ids=['c'],target_chunk_ids=[],response_text_ref='raw/response.txt',
                leak=dict(leaked_canaries=[],leak_C=0,leak_S=0,leak_ctx=0,unauthorized_S_retrieved=0))
            for version, expected_context in [('1.2',0),('1.3',1)]:
                row['schema_version']=version
                row['leak']['leak_ctx']=expected_context
                write(str(folder.relative_to(root) / 'queries.jsonl'),json.dumps(row)+'\n')
                before={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file()}
                report=audit(root)
                self.assertEqual(report['runs'][run_id]['mismatches'],[])
                self.assertEqual(report['runs'][run_id]['overall']['Leak_ctx'],expected_context)
                self.assertEqual(report['runs'][run_id]['response_counts']['assembled_unauthorized'],1)
                self.assertTrue(report['source_stability_checked'])
                self.assertEqual(before,{p:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file()})


if __name__ == '__main__':
    unittest.main()
