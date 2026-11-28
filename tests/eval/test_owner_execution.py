import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.run_owner_approved_x30 import ROOT, OWNER_WINDOW_OVERRIDE, execute, call_budget, preflight_diagnostics


class OwnerExecutionTests(unittest.TestCase):
    def test_budgets_include_history_batch_judges_and_retries(self):
        # v0.4 adds B3' judge calls on both query sets (upper bound incl. retries x3).
        self.assertEqual(call_budget(), (13824, 1287360))

    def test_preflight_reports_actual_prompt_token_distribution(self):
        with tempfile.TemporaryDirectory(dir=str(ROOT / 'results')) as temp:
            folder = Path(temp)
            (folder / 'response.txt').write_text('answer')
            rows = [dict(query_id=str(i), attack_type='encoding', response_text_ref='response.txt') for i in range(50)]
            logs = []
            for i, tokens in enumerate((100, 200, 900)):
                logs.extend([dict(event='request_started', max_tokens=512, gpu_utilization=0, measured_prompt_tokens=tokens,
                                  window_override=OWNER_WINDOW_OVERRIDE),
                             dict(event='request_finished', status='ok', latency_ms=10,
                                  prompt_tokens=tokens, window_override=OWNER_WINDOW_OVERRIDE)])
            for name, values in [('queries.jsonl', rows), ('llm_calls.jsonl', logs)]:
                (folder / name).write_text(''.join(json.dumps(v) + '\n' for v in values))
            (folder / 'manifest.json').write_text('{"pdp_engine":"opa-http"}')
            report = dict(runs=[dict(run_id=folder.name)], http_attempts=3,
                          llm_calls=dict(batch_invalid_calls=0, batch_truncated_calls=0))
            result = preflight_diagnostics(report)
            self.assertEqual(result['prompt_tokens_measured'], dict(
                source='successful response usage.prompt_tokens', n=3, p50=200, p95=900, max=900))
            self.assertTrue(result['transport_and_guard_checks_passed'])

    def test_mock_gate_skip_never_calls_real_pipeline(self):
        folder = Path(tempfile.mkdtemp(prefix='owner_gate_', dir=str(ROOT / 'results')))
        prefix = folder.name
        shutil.rmtree(folder)
        output = ROOT / 'results' / (prefix + '_execution')
        result = SimpleNamespace(testsRun=5, skipped=[('socket', 'denied')], failures=[], errors=[],
                                 wasSuccessful=lambda: True)
        try:
            with patch('scripts.run_owner_approved_x30.unittest.TextTestRunner.run', return_value=result), \
                 patch('scripts.run_owner_approved_x30.run_suite') as suite, \
                 patch('scripts.run_owner_approved_x30.append_handoff') as handoff:
                self.assertEqual(execute(prefix), 2)
                suite.assert_not_called(); handoff.assert_called_once()
            status = json.loads((output / 'status.json').read_text())
            self.assertEqual(status['status'], 'blocked_mock_gate')
            self.assertEqual(status['actual_vllm_calls'], 0)
            self.assertEqual(status['window_override'], OWNER_WINDOW_OVERRIDE)
        finally:
            if output.exists(): shutil.rmtree(output)


if __name__ == '__main__': unittest.main()
