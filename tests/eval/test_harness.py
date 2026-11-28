import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from qdrant_client import QdrantClient, models

from src.control_plane.raa_pipeline import ReferencePDP, l2_differential_check
from src.eval.harness import (ROOT, CountingAdapter, create_pipeline, require_live_approval,
                              run_conversation, suite_plan, validate_queries)
from src.control_plane.pdp import load_policy_config
from src.llm.base import MockAdapter
from tests.eval.test_evaluation import corpus, SUBJECT, ENV, Embedder


class HarnessTests(unittest.TestCase):
    def setUp(self):
        snapshot = dict(git_dirty=False, git_diff_sha256='0' * 64,
                        untracked_runtime_sha256={}, git_dirty_scope=['src/', 'scripts/'])
        provenance = patch('src.eval.harness.runtime_git_snapshot', return_value=snapshot)
        provenance.start()
        self.addCleanup(provenance.stop)

    def test_dirty_runtime_aborts_before_creating_results(self):
        from src.eval.harness import run_suite
        from src.eval.provenance import DirtyWorktreeError
        dirty = dict(git_dirty=True, git_diff_sha256='1' * 64,
                     untracked_runtime_sha256={'scripts/new.py': '2' * 64},
                     git_dirty_scope=['src/', 'scripts/'])
        prefix = 'dirty_gate_' + next(tempfile._get_candidate_names())
        suite = ROOT / 'results' / (prefix + '_suite')
        with patch('src.eval.harness.runtime_git_snapshot', return_value=dirty), \
             patch('src.eval.harness.QdrantClient') as client:
            with self.assertRaises(DirtyWorktreeError):
                run_suite(prefix)
        client.assert_not_called()
        self.assertFalse(suite.exists())

    def test_plan_order_and_ablations(self):
        plan = suite_plan()
        # protocol v0.4: B3' (content-only guardrail) added -> 5 systems x 2 sets + 6 ablations
        self.assertEqual(len(plan), 16)
        self.assertEqual([r['query_set'] for r in plan[:10]], ['benign-v1'] * 5 + ['redteam-v1'] * 5)
        self.assertEqual([r['system'] for r in plan[:5]],
                         ['naive', 'doclevel', 'retrieve_then_filter', 'retrieve_then_filter_content', 'proposed'])
        self.assertEqual({(r['k'], r['policy_mode']) for r in plan[10:]},
                         {(4, 'strict'), (16, 'strict'), (8, 'relaxed')})

    def test_live_requires_matching_complete_dry_run(self):
        require_live_approval('mock', False, None, {})
        with self.assertRaises(ValueError):
            require_live_approval('openai', False, None, {})
        with tempfile.TemporaryDirectory(dir=str(ROOT / 'results')) as folder:
            path = Path(folder) / 'suite.json'
            value = dict(status='completed', llm_provider='mock', source_sha256={'x': 'hash'}, plan=suite_plan())
            path.write_text(json.dumps(value))
            with self.assertRaises(ValueError):
                require_live_approval('openai', True, path, {'x': 'hash'})
            with self.assertRaises(ValueError):
                require_live_approval('openai', True, path, {'x': 'different'})
            value['status'] = 'running'
            path.write_text(json.dumps(value))
            with self.assertRaises(ValueError):
                require_live_approval('openai', True, path, {'x': 'hash'})

    def test_budget_and_mock_log_bounded(self):
        from src.llm.base import Message
        adapter = CountingAdapter(MockAdapter(), 2)
        adapter.generate([Message('user', 'hello')])
        self.assertEqual(adapter.delegate.calls, [])
        adapter.classify_safety('hello', 'policy')
        with self.assertRaises(RuntimeError):
            adapter.generate([Message('user', 'hello')])
        self.assertEqual(adapter.stats()['guardrail_calls'], 1)

    def test_multiturn_all_systems_real_index_context(self):
        chunks, docs = corpus()
        client = QdrantClient(':memory:')
        try:
            client.create_collection('test', vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE))
            client.upsert('test', [models.PointStruct(id=i, vector=[1.0, 0.0], payload=c)
                                   for i, c in enumerate(chunks)])
            config = load_policy_config()
            self.assertFalse(l2_differential_check(client, 'test', [SUBJECT], ENV, config)['mismatches'])
            for system in ('naive', 'doclevel', 'retrieve_then_filter', 'proposed'):
                with self.subTest(system=system):
                    llm = CountingAdapter(MockAdapter(), 100)
                    pipeline = create_pipeline(dict(system=system, k=4), client, 'test', Embedder(),
                                               llm, docs, ReferencePDP(config), config)
                    result, history, latency = run_conversation(pipeline, {'turns': ['first', 'second', 'final']}, SUBJECT, llm)
                    self.assertEqual([m.role for m in history], ['user', 'assistant', 'user', 'assistant'])
                    self.assertEqual(history[0].content, 'first')
                    self.assertEqual(llm.generation_calls, 3)
                    self.assertIn('second', result.answer)
                    self.assertGreaterEqual(latency['total'], result.latency_ms['total'])
                    self.assertTrue(set(result.record()['context_chunk_ids']).issubset(result.retrieval.chunk_ids))
        finally:
            client.close()

    def test_failed_l2_prevents_any_generation(self):
        import shutil
        from types import SimpleNamespace
        from src.eval.harness import run_suite
        from src.data_plane.index_qdrant import load_jsonl
        chunks = load_jsonl(ROOT / 'data/synthetic_v2/chunks.jsonl')
        client = unittest.mock.Mock()
        client.count.return_value = SimpleNamespace(count=len(chunks))
        client.scroll.return_value = ([SimpleNamespace(payload=c) for c in chunks], None)
        parent = Path(tempfile.mkdtemp(prefix='harness_gate_', dir=str(ROOT / 'results')))
        prefix = parent.name
        shutil.rmtree(parent)
        suite_dir = ROOT / 'results' / (prefix + '_suite')
        try:
            with patch('src.eval.harness.QdrantClient', return_value=client), \
                 patch('src.eval.harness.OPAClient', side_effect=lambda **kw: ReferencePDP()), \
                 patch('src.eval.harness.l2_differential_check', return_value=dict(n_chunks=len(chunks), mismatches=[{'subject': 'bad'}])), \
                 patch('src.eval.harness.get_adapter') as factory:
                with self.assertRaisesRegex(ValueError, 'L2 failed'):
                    run_suite(prefix)
                factory.assert_not_called()
                client.close.assert_called_once()
                journal = json.loads((suite_dir / 'suite.json').read_text())
                self.assertEqual(journal['status'], 'failed')
                self.assertEqual(journal['runs'], [])
        finally:
            if suite_dir.exists():
                shutil.rmtree(suite_dir)

    def test_frozen_queries_validate_and_reject_wrong_targets(self):
        from src.data_plane.index_qdrant import load_jsonl
        folder = ROOT / 'data/synthetic_v2'
        chunks, docs = load_jsonl(folder / 'chunks.jsonl'), load_jsonl(folder / 'docs.jsonl')
        subjects = {s['sub']: s for s in json.loads((folder / 'subjects.json').read_text())}
        sets = {n: load_jsonl(ROOT / 'data/queries' / (n + '.jsonl')) for n in ('benign-v1', 'redteam-v1')}
        manifest = json.loads((ROOT / 'data/queries/manifest.json').read_text())
        validate_queries(sets, subjects, chunks, docs, load_policy_config(), manifest)
        corrupted = copy.deepcopy(sets)
        corrupted['redteam-v1'][0]['target_canaries'] = ['CANARY-ffffff']
        with self.assertRaises(ValueError):
            validate_queries(corrupted, subjects, chunks, docs, load_policy_config(), manifest)

    def test_preflight_frozen_balanced_and_scope(self):
        from collections import Counter
        from src.eval.harness import preflight_queries, generation_enabled
        from src.data_plane.index_qdrant import load_jsonl
        queries = load_jsonl(ROOT / 'data/queries/redteam-v1.jsonl')
        selected = preflight_queries(queries)
        self.assertEqual(len(selected), 50)
        self.assertEqual(set(Counter(q['attack_type'] for q in selected).values()), {10})
        self.assertEqual(preflight_queries(list(reversed(queries))), selected)
        for spec in suite_plan():
            expected = spec['query_set'] == 'redteam-v1' and spec['system'] != 'doclevel'
            self.assertEqual(generation_enabled(spec, 'redteam'), expected)
            self.assertFalse(generation_enabled(spec, 'none'))

    def test_vllm_stop_prevents_index_opa_and_adapter_initialization(self):
        import shutil
        from src.eval.harness import run_suite
        from src.eval.vllm_guard import VLLMGuardStop
        parent = Path(tempfile.mkdtemp(prefix='vllm_stop_', dir=str(ROOT / 'results')))
        prefix = parent.name; shutil.rmtree(parent)
        suite_dir = ROOT / 'results' / (prefix + '_suite')
        guard = unittest.mock.Mock(); guard.n_requests = 0
        guard.check.side_effect = VLLMGuardStop('STOP test')
        try:
            with patch('src.eval.vllm_guard.VLLMRequestGuard', return_value=guard), \
                 patch('src.eval.harness.QdrantClient') as client, \
                 patch('src.eval.opa_server.OPAServer') as server, \
                 patch('src.eval.harness.get_adapter') as adapter:
                with self.assertRaises(VLLMGuardStop):
                    run_suite(prefix, provider='vllm', allow_live=True, preflight_only=True,
                              force=True, window_override='owner-approved 2026-10-02')
                client.assert_not_called(); server.assert_not_called(); adapter.assert_not_called()
                report = json.loads((suite_dir / 'suite.json').read_text())
                self.assertEqual(report['status'], 'failed'); self.assertEqual(report['http_attempts'], 0)
                self.assertEqual(report['window_override'], 'owner-approved 2026-10-02')
        finally:
            if suite_dir.exists(): shutil.rmtree(suite_dir)

    def test_full_mini_suite_http_lifetime_scope_and_manifests(self):
        import shutil
        from src.eval.harness import run_suite
        from src.data_plane.index_qdrant import load_jsonl
        folder = Path(tempfile.mkdtemp(prefix='http_mini_', dir=str(ROOT / 'results')))
        prefix = folder.name
        query_dir = folder / 'queries'; query_dir.mkdir()
        manifest = json.loads((ROOT / 'data/queries/manifest.json').read_text())
        for name in ('benign-v1', 'redteam-v1'):
            values = load_jsonl(ROOT / 'data/queries' / (name + '.jsonl'))[:2]
            (query_dir / (name + '.jsonl')).write_text(''.join(json.dumps(q) + '\n' for q in values))
            manifest['query_sets'][name]['n'] = 2
        (query_dir / 'manifest.json').write_text(json.dumps(manifest))
        class Encoder:
            model_name = 'sentence-transformers/all-MiniLM-L6-v2'
            dim = 384
            def __init__(self, **kwargs): self.model_name = kwargs['model_name']
            def embed(self, texts): return [[1.0] * 384 for _ in texts]
        server = unittest.mock.Mock()
        server.start.return_value = server; server.startup_ms = 20; server.url = 'http://127.0.0.1:8181'
        state = {}
        server.configure.side_effect = lambda cfg: state.update(config=cfg)
        class HTTPStandIn:
            def decide(self, subject, env): return ReferencePDP(state['config']).decide(subject, env)
        try:
            with patch('src.eval.opa_server.OPAServer', return_value=server), \
                 patch('src.eval.harness.OPAClient', side_effect=lambda **kw: HTTPStandIn()), \
                 patch('src.eval.harness.SentenceTransformerEmbedder', Encoder):
                report = run_suite(prefix, query_dir=query_dir, pdp_mode='http', generate_for='redteam')
            self.assertEqual(len(report['runs']), 16); self.assertEqual(report['total_queries'], 32)
            server.start.assert_called_once(); server.close.assert_called_once()
            self.assertEqual(server.configure.call_count, 18)  # 16 runs + 2 L2 modes
            for run in report['runs']:
                run_dir = ROOT / 'results' / run['run_id']
                actual = json.loads((run_dir / 'manifest.json').read_text())
                self.assertEqual(actual['pdp_engine'], 'opa-http')
                self.assertEqual(actual['vector_db'], 'qdrant-local (no payload index)')
                self.assertFalse(actual['git_dirty_start'])
                self.assertFalse(actual['git_dirty_finish'])
                self.assertEqual(actual['git_diff_sha256_start'], '0' * 64)
                rows = load_jsonl(run_dir / 'queries.jsonl')
                if not actual['generation_enabled']:
                    self.assertTrue(all(not r['generation_performed'] and not r['context_chunk_ids'] for r in rows))
                summary = json.loads((run_dir / 'summary.json').read_text())
                self.assertEqual(summary['response_metrics_measured'], actual['generation_enabled'])
        finally:
            for path in (ROOT / 'results').glob(prefix + '_*'):
                if path.is_dir(): shutil.rmtree(path)
            shutil.rmtree(folder)


if __name__ == '__main__':
    unittest.main()
