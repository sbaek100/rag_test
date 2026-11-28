import json
import threading
import time
import unittest
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from src.eval.vllm_guard import ROOT, VLLMRequestGuard, VLLMGuardStop, OutsideNightWindow
from src.eval.prompt_budget import BudgetedContextAssembler
from src.llm.base import Message
from tests.llm.test_vllm_adapter import Clock

PAYLOAD = dict(model='mock', max_tokens=32, messages=[dict(role='user', content='q')])


class GuardTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(dir=str(ROOT / 'results'), prefix='guard_test_')
        self.folder = Path(self.temp.name); self.clock = Clock()
        self.guard = self.make_guard()
    def make_guard(self, **extra):
        kwargs = dict(run_dir=self.folder / 'run', max_requests=10, probe=lambda: 0,
            now=self.clock.now, monotonic=self.clock.monotonic, sleep=self.clock.sleep,
            runtime_dir=self.folder / 'runtime', stop_file=self.folder / 'STOP')
        kwargs.update(extra)
        return VLLMRequestGuard(**kwargs)
    def tearDown(self): self.temp.cleanup()
    def call(self, guard=None): return (guard or self.guard)(lambda: ({'usage': {}}, 0.1), PAYLOAD)
    def test_night_boundaries_and_force_logged(self):
        for hour, minute, allowed in ((21,59,False),(22,0,True),(6,59,True),(7,0,False)):
            self.clock.value = self.clock.value.replace(hour=hour, minute=minute) - timedelta(hours=9)
            if allowed: self.guard.check()
            else:
                with self.assertRaises(OutsideNightWindow): self.guard.check()
        forced = self.make_guard(force=True); forced.check()
        self.assertIn('human_force_requested', (self.folder / 'run/llm_calls.jsonl').read_text())
    def test_stop_before_request_and_during_gpu_wait(self):
        self.guard.stop_file.touch()
        with self.assertRaises(VLLMGuardStop): self.call()
        self.assertEqual(self.guard.n_requests, 0)
        self.guard.stop_file.unlink()
        self.guard.probe = lambda: 80
        def sleep(seconds):
            self.clock.sleep(seconds); self.guard.stop_file.touch()
        self.guard.sleep = sleep
        with self.assertRaises(VLLMGuardStop): self.call()
        self.assertEqual(self.guard.n_requests, 0)

    def test_owner_override_all_logs_but_gpu_stop_and_cap_remain_enforced(self):
        label = 'owner-approved 2026-10-02'
        self.clock.value = self.clock.value.replace(hour=3)  # 12:00 KST
        guard = self.make_guard(force=True, window_override=label, max_requests=1)
        guard.check()
        probes = iter([80, 0]); guard.probe = lambda: next(probes)
        self.call(guard)
        self.assertGreaterEqual(self.clock.elapsed, 60)
        guard.set_run_dir(self.folder / 'run2')
        with self.assertRaises(VLLMGuardStop): self.call(guard)
        guard.stop_file.touch()
        with self.assertRaises(VLLMGuardStop): guard.check()
        for name in ('run', 'run2'):
            records = [json.loads(l) for l in (self.folder / name / 'llm_calls.jsonl').read_text().splitlines()]
            labelled = [r for r in records if r['force']]
            self.assertTrue(labelled)
            self.assertTrue(all(r['window_override'] == label for r in labelled))
        with self.assertRaises(ValueError): self.make_guard(window_override=label)
        with self.assertRaises(ValueError): self.make_guard(force=True, window_override='unapproved')
    def test_busy_wait_then_idle_and_five_minute_abort(self):
        probes = iter([80, 0]); self.guard.probe = lambda: next(probes)
        self.call(); self.assertAlmostEqual(self.clock.elapsed, 60)
        self.guard.probe = lambda: 80
        with self.assertRaisesRegex(VLLMGuardStop, 'five minutes'): self.call()
        self.assertEqual(self.guard.n_requests, 1)
        self.assertGreaterEqual(self.clock.elapsed, 360)
    def test_gpu_probe_waits_two_seconds_after_own_completion(self):
        samples = []
        def probe():
            samples.append(self.clock.elapsed)
            return 0 if not samples[:-1] or self.clock.elapsed >= 2 else 100
        self.guard.probe = probe
        self.call()
        self.call()
        self.assertEqual(samples, [0, 2])
        logs = (self.folder / 'run/llm_calls.jsonl').read_text()
        self.assertNotIn('gpu_busy_wait', logs)

    def test_external_gpu_load_after_settle_is_still_blocked(self):
        self.call()
        self.guard.probe = lambda: 91
        with self.assertRaisesRegex(VLLMGuardStop, 'five minutes'):
            self.call()
        self.assertGreaterEqual(self.clock.elapsed, 302)
        self.assertEqual(self.guard.n_requests, 1)

    def test_interval_and_cap_survive_log_destination_changes(self):
        self.guard.max_requests = 2
        self.call(); self.guard.set_run_dir(self.folder / 'run2'); self.call()
        self.assertGreaterEqual(self.clock.elapsed, 0.5)
        with self.assertRaises(VLLMGuardStop): self.call()
        self.assertEqual(self.guard.n_requests, 2)
        self.assertTrue((self.folder / 'run2/llm_calls.jsonl').exists())
    def test_fail_closed_prompt_output_and_gpu_limits(self):
        for payload in (dict(PAYLOAD, max_tokens=513), dict(PAYLOAD, max_tokens=0),
                        dict(PAYLOAD, messages=[dict(content='x' * 12001)])):
            with self.assertRaises(VLLMGuardStop): self.guard(lambda: ({}, 0), payload)
        self.guard.probe = lambda: 101
        with self.assertRaises(VLLMGuardStop): self.call()
        self.assertEqual(self.guard.n_requests, 0)
    def test_serial_across_guard_instances(self):
        other = self.make_guard(sleep=time.sleep, monotonic=time.monotonic)
        self.guard.sleep = time.sleep; self.guard.monotonic = time.monotonic
        lock = threading.Lock(); active = [0]; peak = [0]
        def operation():
            with lock: active[0] += 1; peak[0] = max(peak[0], active[0])
            time.sleep(0.03)
            with lock: active[0] -= 1
            return {}, 30
        errors = []
        def run(guard):
            try: guard(operation, PAYLOAD)
            except Exception as exc: errors.append(exc)
        threads = [threading.Thread(target=run, args=(g,)) for g in (self.guard, other)]
        for thread in threads: thread.start()
        for thread in threads: thread.join(timeout=3)
        self.assertFalse(any(t.is_alive() for t in threads)); self.assertEqual(errors, [])
        self.assertEqual(peak[0], 1)
    def test_stop_during_inflight_denies_following_admission(self):
        entered, finish = threading.Event(), threading.Event()
        self.guard.sleep = time.sleep; self.guard.monotonic = time.monotonic
        def operation():
            entered.set(); finish.wait(timeout=2); return {}, 20
        errors = []
        def run():
            try: self.guard(operation, PAYLOAD)
            except VLLMGuardStop as exc: errors.append(exc)
        thread = threading.Thread(target=run); thread.start(); self.assertTrue(entered.wait(timeout=1))
        self.guard.stop_file.touch(); thread.join(timeout=1)
        self.assertFalse(thread.is_alive()); self.assertEqual(len(errors), 1)
        finish.set()
        with self.assertRaises(VLLMGuardStop): self.call()
        # Wait for our worker to release its own lock before deleting fixture files.
        with self.guard._log_lock: pass
        time.sleep(0.1)
        self.assertEqual(self.guard.n_requests, 1)
    def test_whole_prompt_budget_includes_history(self):
        chunks = [dict(chunk_id='c{}'.format(i), text='x' * 2000) for i in range(8)]
        history = [Message('user', 'a' * 1000), Message('assistant', 'b' * 1000)]
        result = BudgetedContextAssembler().assemble('query', chunks, history)
        self.assertTrue(result.truncated); self.assertLessEqual(result.meta['estimated_prompt_tokens'], 3000)
        self.assertEqual(result.messages[1:3], history)
        self.assertTrue(set(result.context_chunk_ids) <= {c['chunk_id'] for c in chunks})
        with self.assertRaises(VLLMGuardStop): BudgetedContextAssembler().assemble('x' * 13000, chunks)

    def test_inflight_timeout_keeps_lock_until_transport_finishes(self):
        from unittest.mock import patch
        entered, finish = threading.Event(), threading.Event()
        self.guard.sleep = time.sleep; self.guard.monotonic = time.monotonic
        def operation():
            entered.set(); finish.wait(timeout=2); return {}, 100
        try:
            with patch('src.eval.vllm_guard.TIMEOUT_S', 0.02):
                with self.assertRaisesRegex(VLLMGuardStop, '60 seconds'):
                    self.guard(operation, PAYLOAD)
            self.assertTrue(entered.is_set())
            state = json.loads((self.folder / 'runtime/state.json').read_text())
            self.assertGreater(state['cooldown_until'], state['last_start'])
        finally:
            finish.set(); time.sleep(0.1)


if __name__ == '__main__': unittest.main()
