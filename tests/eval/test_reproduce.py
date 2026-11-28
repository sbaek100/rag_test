"""X-40 isolation, stage barriers, and provider selection without any live calls."""
import contextlib
import io
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import reproduce as r


class ReproduceTests(unittest.TestCase):
    def setUp(self):
        # Every generated corpus/run fixture, including JSONL, stays in tests/.
        self.temp = tempfile.TemporaryDirectory(dir=str(r.ROOT / 'tests'), prefix='reproduce_fixture_')
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        root_patch = patch.object(r, 'ROOT', root)
        root_patch.start()
        self.addCleanup(root_patch.stop)
        env_patch = patch.dict(os.environ)
        env_patch.start()
        self.addCleanup(env_patch.stop)
        git_patch = patch.object(r, 'git', return_value='synthetic-fixture-commit')
        git_patch.start()
        self.addCleanup(git_patch.stop)
        (root / 'data/index').mkdir(parents=True)
        (root / 'results').mkdir()
        self.prefix = 'repro_test_' + next(tempfile._get_candidate_names())
        self.paths = r.layout(self.prefix)
    def tearDown(self):
        for path in self.paths.values():
            if path.exists():
                shutil.rmtree(path)
    def args(self, **extra):
        values = dict(prefix=self.prefix, live=False, smoke=False, plan=False, live_max_calls=50000,
                      dirty_owner_override=None)
        values.update(extra)
        return SimpleNamespace(**values)
    def test_prefix_refuses_existing_execution_names_and_traversal(self):
        for prefix in ('20261002_x30_owner2', '../repro_bad', 'repro_/bad', 'repro_'):
            with self.assertRaises(ValueError): r.layout(prefix)
        self.assertTrue(all(r.ROOT in p.resolve().parents for p in self.paths.values()))
        self.assertEqual(self.paths['index'].parent, r.ROOT / 'data/index')
    def test_plan_default_is_mock_and_has_no_writes(self):
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            self.assertEqual(r.execute(self.args(plan=True)), 0)
        plan = json.loads(stream.getvalue())
        self.assertEqual(plan['stages'], r.stage_plan(False))
        self.assertNotIn('live_suite', plan['stages'])
        self.assertFalse(any(p.exists() for p in self.paths.values()))
    def test_mock_stages_are_sequential_and_failure_stops_before_queries(self):
        actions = ['corpus_stage', 'index_stage', 'l2_stage', 'benign_stage',
                   'redteam_stage', 'suite_stage', 'table_stage']
        observed = []
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(r, 'environment_record', return_value={'seed': 42}))
            for action in actions:
                def invoke(*args, name=action):
                    observed.append(name)
                    if name == 'l2_stage': raise RuntimeError('L2 mismatch')
                stack.enter_context(patch.object(r, action, side_effect=invoke))
            with self.assertRaisesRegex(RuntimeError, 'L2 mismatch'):
                r.execute(self.args())
        self.assertEqual(observed, actions[:3])
        doc = json.loads((self.paths['package'] / 'reproduction.json').read_text())
        self.assertEqual(doc['status'], 'failed')
        self.assertEqual(doc['completed_stages'], ['corpus_v2', 'qdrant_cpu'])
    def test_existing_prefix_is_never_overwritten(self):
        self.paths['index'].mkdir()
        marker = self.paths['index'] / 'sentinel'
        marker.write_text('keep')
        with patch.object(r, 'environment_record') as env:
            with self.assertRaisesRegex(ValueError, 'already exists'): r.execute(self.args())
            env.assert_not_called()
        self.assertEqual(marker.read_text(), 'keep')
        self.assertNotEqual(tempfile.tempdir, str(r.ROOT / 'data/index/test_tmp'))
    def test_benign_builder_serializes_in_private_namespace(self):
        source = r.ROOT / 'src/data_plane/generate_benign_queries.py'
        source.parent.mkdir(parents=True)
        source.write_text('# synthetic generator provenance fixture\n')
        stats = dict(n_selected_docs=1, n_subjects=6, per_pattern=100, selected_docs_by_pattern={'O': 1})
        with patch('src.data_plane.generate_benign_queries.build_queries', return_value=([{'query_id':'bn_1'}], stats)), \
             patch('src.data_plane.generate_benign_queries.write_queries') as canonical_writer:
            r.benign_stage(self.args(), self.paths, {})
            canonical_writer.assert_not_called()
        self.assertTrue((self.paths['queries'] / 'benign-v1.jsonl').exists())
        manifest = json.loads((self.paths['queries'] / 'manifest.json').read_text())
        self.assertEqual(manifest['query_sets']['benign-v1']['n'], 1)
        self.assertEqual(manifest['query_sets']['benign-v1']['seed'], 42)

    def test_live_flag_adds_preflight_and_rejects_smoke(self):
        self.assertEqual(r.stage_plan(True)[-3:], ['live_preflight', 'live_suite', 'live_tables'])
        with self.assertRaisesRegex(ValueError, 'cannot qualify'): r.execute(self.args(live=True, smoke=True))
    def test_mock_suite_ignores_vllm_environment_and_uses_private_paths(self):
        from src.eval.harness import run_suite
        record = {}
        with patch.dict(os.environ, {'LLM_PROVIDER': 'vllm'}), \
             patch('src.eval.harness.run_suite', return_value={'runs': []}) as suite, \
             patch.object(r, 'normalize_result_contract'):
            r.suite_stage(self.args(), self.paths, record)
        self.assertEqual(suite.call_args.kwargs['provider'], 'mock')
        self.assertEqual(suite.call_args.kwargs['corpus_dir'], self.paths['corpus'])
        self.assertEqual(suite.call_args.kwargs['index_dir'], self.paths['index'])
        self.assertEqual(suite.call_args.kwargs['query_dir'], self.paths['queries'])
        self.assertNotIn('allow_live', suite.call_args.kwargs)
    def test_live_preflight_and_full_suite_use_http_and_own_report(self):
        with patch('src.eval.harness.run_suite', return_value={}) as suite, \
             patch.object(r, 'validate_live_preflight') as gate, \
             patch.object(r, 'normalize_result_contract'):
            r.suite_stage(self.args(live=True), self.paths, {}, provider='vllm', preflight=True)
            gate.assert_called_once()
            self.assertTrue(suite.call_args.kwargs['preflight_only'])
            self.assertEqual(suite.call_args.kwargs['pdp_mode'], 'http')
            self.assertNotIn('force', suite.call_args.kwargs)
            r.suite_stage(self.args(live=True), self.paths, {}, provider='vllm')
            self.assertEqual(suite.call_args.kwargs['preflight_report'],
                             r.ROOT / 'results' / (self.prefix + '_live_preflight_suite/suite.json'))
    def test_future_live_gate_rejects_invalid_judges_or_empty_responses(self):
        report = dict(status='completed', total_queries=50, runs=[],
                      llm_calls=dict(batch_invalid_calls=1, batch_truncated_calls=0))
        with self.assertRaisesRegex(RuntimeError, 'quality/parse'):
            r.validate_live_preflight(report, self.prefix)
        folder = self.paths['package']
        folder.mkdir()
        run_id = self.prefix + '_live_preflight_retrieve_then_filter'
        run = r.ROOT / 'results' / run_id
        try:
            run.mkdir()
            (run / 'response.txt').write_text('')
            (run / 'queries.jsonl').write_text('{"response_text_ref":"response.txt"}\n')
            report['llm_calls']['batch_invalid_calls'] = 0
            report['runs'] = [dict(run_id=run_id)]
            with self.assertRaisesRegex(RuntimeError, 'empty'):
                r.validate_live_preflight(report, self.prefix)
        finally:
            shutil.rmtree(run)

    def test_preflight_rejects_run_id_path_traversal_before_reading_outputs(self):
        report = dict(status='completed', total_queries=50,
            llm_calls=dict(batch_invalid_calls=0, batch_truncated_calls=0),
            runs=[dict(run_id=self.prefix + '_live_preflight_../foreign')])
        with self.assertRaisesRegex(ValueError, 'namespace'):
            r.validate_live_preflight(report, self.prefix)

    def test_tables_keep_factor_combinations_separate(self):
        runs = [dict(run_id='repro_test_run_{}'.format(i), k=k, policy_mode=mode)
                for i, (k, mode) in enumerate([(8,'strict'), (4,'strict'), (16,'strict'), (8,'relaxed')])]
        with patch('paper.analysis.analyze_runs.main', return_value=0) as analyze:
            r.table_stage(self.args(), self.paths, {'mock_suite': {'runs': runs}})
        self.assertEqual(analyze.call_count, 4)
        for call, run in zip(analyze.call_args_list, runs):
            self.assertEqual(call.args[0][0], str(r.ROOT / 'results' / run['run_id']))
            self.assertIn('--allow-unverified', call.args[0])
            self.assertNotIn('--all', call.args[0])
            if (run['k'], run['policy_mode']) == (8, 'strict'):
                self.assertNotIn('--k', call.args[0])
                self.assertNotIn('--policy-mode', call.args[0])
            else:
                argv = call.args[0]
                self.assertEqual(argv[argv.index('--k') + 1], str(run['k']))
                self.assertEqual(argv[argv.index('--policy-mode') + 1], run['policy_mode'])

    def _table_fixture_runs(self):
        runs = []
        for k, mode in ((8, 'strict'), (4, 'strict'), (16, 'strict'), (8, 'relaxed')):
            run_id = '{}_proposed_k{}_{}'.format(self.prefix, k, mode)
            folder = r.ROOT / 'results' / run_id
            folder.mkdir()
            (folder / 'manifest.json').write_text(json.dumps(dict(
                run_id=run_id, system='proposed', query_set='benign-v1', k=k, policy_mode=mode)))
            (folder / 'summary.json').write_text(json.dumps(dict(verified_by=None)))
            row = dict(query_id='bn_fixture', turns=['synthetic public query'],
                       subject={'sub': 'fixture_subject'}, target_pattern='O', target_chunk_ids=['o'],
                       utility={'valid_O_retrieved': 1, 'available_O_in_targets': 1},
                       latency_ms={'search': float(k), 'generation': 0.0, 'total': float(k)})
            (folder / 'queries.jsonl').write_text(json.dumps(row) + '\n')
            runs.append(dict(run_id=run_id, k=k, policy_mode=mode))
        self.paths['package'].mkdir()
        return runs

    def test_tables_contain_rows_for_main_and_each_ablation(self):
        runs = self._table_fixture_runs()
        # Use the real analyzer, not a mock that can hide empty tables.
        r.table_stage(self.args(), self.paths, {'mock_suite': {'runs': runs}})
        for run in runs:
            with self.subTest(k=run['k'], mode=run['policy_mode']):
                out = self.paths['package'] / 'tables/mock' / 'k{}_{}'.format(run['k'], run['policy_mode'])
                numbers = json.loads((out / 'numbers.json').read_text())
                self.assertEqual(numbers['configuration'], dict(k=run['k'], policy_mode=run['policy_mode']))
                self.assertEqual(numbers['utility']['systems']['proposed']['micro'], 1.0)
                self.assertEqual(numbers['latency']['proposed']['search']['p50'], float(run['k']))
                self.assertIn('| RaA |', (out / 'tables.md').read_text())
                self.assertTrue(numbers['draft'])

    def test_tables_abort_on_missing_configuration(self):
        runs = self._table_fixture_runs()
        # A suite entry claiming k4 points to a manifest with a different k.
        # The real analyzer must reject it instead of writing an empty table.
        manifest = r.ROOT / 'results' / runs[1]['run_id'] / 'manifest.json'
        data = json.loads(manifest.read_text())
        data['k'] = 8
        manifest.write_text(json.dumps(data))
        with self.assertRaisesRegex(RuntimeError, r'k4/strict \(exit 2\)'):
            r.table_stage(self.args(), self.paths, {'mock_suite': {'runs': runs}})
        tables = self.paths['package'] / 'tables/mock'
        self.assertTrue((tables / 'k8_strict/tables.md').exists())
        self.assertFalse((tables / 'k4_strict/tables.md').exists())
        self.assertFalse((tables / 'k16_strict').exists())

    def test_tables_abort_before_analyzer_on_empty_group(self):
        runs = self._table_fixture_runs()
        del runs[1]  # no k4/strict entry in the suite
        with self.assertRaisesRegex(RuntimeError, r'k4/strict \(no runs\)'):
            r.table_stage(self.args(), self.paths, {'mock_suite': {'runs': runs}})
        tables = self.paths['package'] / 'tables/mock'
        self.assertFalse((tables / 'k4_strict').exists())
        self.assertFalse((tables / 'k16_strict').exists())

    def test_result_normalization_handles_disabled_generation_assembled_leak(self):
        from tests.eval.test_evaluation import corpus, SUBJECT, ENV
        chunks, _ = corpus()
        self.paths['corpus'].mkdir()
        (self.paths['corpus'] / 'chunks.jsonl').write_text(''.join(json.dumps(c)+'\n' for c in chunks))
        prefix = self.prefix + '_mock'
        run_id = prefix + '_naive'
        folder = r.ROOT / 'results' / run_id
        suite = r.ROOT / 'results' / (prefix + '_suite')
        try:
            folder.mkdir(); suite.mkdir()
            from src.eval.leak_detector import LeakDetector
            allowed = LeakDetector(chunks).authorized(SUBJECT, ENV)
            secret = next(c['chunk_id'] for c in chunks if c['chunk_id'] not in allowed)
            row = dict(schema_version='1.2', subject=SUBJECT, eval_env=ENV,
                       context_chunk_ids=[], assembled_chunk_ids=[secret], leak={'leak_ctx':0})
            (folder / 'queries.jsonl').write_text(json.dumps(row)+'\n')
            for name in ('manifest.json','summary.json'):
                (folder / name).write_text('{"schema_version":"1.2","verified_by":null}')
            report = dict(schema_version='1.2', runs=[dict(run_id=run_id, policy_mode='strict')])
            r.normalize_result_contract(report, prefix, self.paths['corpus'])
            row = json.loads((folder / 'queries.jsonl').read_text())
            self.assertEqual(row['schema_version'], '1.3')
            self.assertEqual(row['leak']['leak_ctx'], 1)
            doc = json.loads((folder / 'summary.json').read_text())
            self.assertIsNone(doc['verified_by'])
            self.assertEqual(doc['producer_schema_version'], '1.2')
        finally:
            shutil.rmtree(folder); shutil.rmtree(suite)

    def test_cpu_offline_settings_and_cache_are_project_local(self):
        original_cache = tempfile.tempdir
        with patch.dict(os.environ, {'TMPDIR': '/synthetic/original'}, clear=False):
            state = r.configure_environment()
            self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '')
            self.assertEqual(os.environ['HF_HUB_OFFLINE'], '1')
            self.assertEqual(os.environ['OPENBLAS_NUM_THREADS'], '1')
            self.assertEqual(os.environ['SENTENCE_TRANSFORMERS_HOME'], str(r.CACHE))
            self.assertEqual(tempfile.tempdir, str(r.ROOT / 'data/index/test_tmp'))
            r.restore_environment(state)
            self.assertEqual(os.environ['TMPDIR'], '/synthetic/original')
            self.assertEqual(tempfile.tempdir, original_cache)


if __name__ == '__main__': unittest.main()
