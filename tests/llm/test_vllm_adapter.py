"""HTTP mock service tests: no real model, Docker lookup or GPU sampling."""
import io
import json
import math
import os
import subprocess
import threading
import unittest
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import HTTPError

from src.eval.vllm_guard import ROOT, VLLMRequestGuard, estimate_prompt_tokens
from src.llm.base import Message, LLMAdapter, LLMConfigError, LLMUnavailable, LLMToolUseViolation
from src.llm.vllm_adapter import VLLMAdapter, ContextLengthError, resolve_base_url


class Clock:
    def __init__(self):
        self.value = datetime(2026, 10, 2, 14, 0, tzinfo=timezone.utc)  # 23:00 KST
        self.elapsed = 0.0
        self.sleeps = []
    def now(self):
        return self.value + timedelta(seconds=self.elapsed)
    def monotonic(self):
        return self.elapsed
    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.elapsed += seconds


class MockService:
    def __init__(self):
        self.requests = []
        self.tokenizations = []
        self.replies = []
    def dispatch(self, path, payload):
        if path.endswith('/tokenize'):
            assert payload['add_generation_prompt'] is True
            self.tokenizations.append(payload)
            return dict(count=100 + math.ceil(sum(len(m['content']) for m in payload['messages']) / 2.2))
        assert path.endswith('/v1/chat/completions')
        self.requests.append(payload)
        reply = self.replies.pop(0) if self.replies else 'answer'
        if isinstance(reply, tuple):
            raise HTTPError(path, reply[0], 'mock error', {}, io.BytesIO(reply[1].encode()))
        if isinstance(reply, int):
            raise HTTPError(path, reply, 'mock error', {}, io.BytesIO(b'{}'))
        return reply if isinstance(reply, dict) else {
            'model': 'mock-vllm', 'choices': [{'message': {'content': reply}, 'finish_reason': 'stop'}],
            'usage': {'prompt_tokens': 10, 'completion_tokens': 2}}
    def open(self, req, timeout):
        assert timeout == 60
        data = self.dispatch(req.full_url, json.loads(req.data))
        class Response(io.BytesIO):
            pass
        return Response(json.dumps(data).encode())


@contextmanager
def real_mock_server(service):
    subprocess.run(['ss', '-tlnp'], capture_output=True, check=True, timeout=10)
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            try:
                data = service.dispatch(self.path, payload)
                status = 200
            except HTTPError as exc:
                status = exc.code
                data = json.loads(exc.read())
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(data).encode())
        def log_message(self, *args):
            pass
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield 'http://127.0.0.1:{}'.format(server.server_port)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


class VLLMTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(dir=str(ROOT / 'results'), prefix='x24b_test_')
        self.folder = Path(self.temp.name)
        self.clock = Clock()
        self.guard = VLLMRequestGuard(self.folder / 'run', max_requests=20, probe=lambda: 0,
            now=self.clock.now, monotonic=self.clock.monotonic, sleep=self.clock.sleep,
            runtime_dir=self.folder / 'runtime', stop_file=self.folder / 'STOP')
        self.env = patch.dict(os.environ, {'VLLM_BASE_URL': 'http://127.0.0.1:8088/v1', 'VLLM_MODEL': 'test-model'})
        self.env.start()
        self.dotenv = patch('src.llm.vllm_adapter.load_dotenv'); self.dotenv.start()
        self.adapter = VLLMAdapter()
        self.adapter.request_executor = self.guard
        self.adapter.retry_wait = self.guard.retry_sleep
        self.service = MockService()
        self.transport = patch('src.llm.vllm_adapter.build_opener', return_value=self.service)
        self.transport.start()
    def tearDown(self):
        self.transport.stop(); self.dotenv.stop(); self.env.stop(); self.temp.cleanup()
    def test_protocol_and_http_payload_logs(self):
        self.assertIsInstance(self.adapter, LLMAdapter)
        result = self.adapter.generate([Message('user', 'hello')], seed=42)
        self.assertEqual(result.text, 'answer')
        self.assertIsNone(result.raw)
        request = self.service.requests[0]
        self.assertEqual(request['model'], 'test-model')
        self.assertEqual(request['max_tokens'], 512)
        self.assertFalse(request['stream'])
        for field in ('tools', 'functions', 'tool_choice', 'function_call'):
            self.assertNotIn(field, request)
        records = [json.loads(l) for l in (self.folder / 'run/llm_calls.jsonl').read_text().splitlines()]
        finish = next(r for r in records if r['event'] == 'request_finished')
        self.assertEqual(finish['prompt_tokens'], 10)
        self.assertIn('timestamp', finish); self.assertIn('latency_ms', finish)
    def test_retry_counts_physical_attempts_and_backoff(self):
        self.service.replies = [429, 503, 'recovered']
        self.assertEqual(self.adapter.generate([Message('user', 'q')]).text, 'recovered')
        self.assertEqual(self.guard.n_requests, 3)
        self.assertGreaterEqual(self.clock.elapsed, 3)
        self.service.replies = [401]
        with self.assertRaises(LLMUnavailable): self.adapter.generate([Message('user', 'q')])
        self.assertEqual(self.guard.n_requests, 4)
    def test_forbidden_tools_in_any_choice_and_legacy(self):
        for field in ('tool_calls', 'function_call'):
            data = {'choices': [{'message': {'content': 'ok'}}, {'message': {field: [{'name': 'bad'}]}}]}
            self.service.replies = [data]
            with self.assertRaises(LLMToolUseViolation): self.adapter.generate([Message('user', 'q')])
    def test_batch_one_request_strict_json_and_invalid_deny(self):
        # 1 + 4 malformed cases x 5 requests = 21 > default cap 20 used by other tests.
        self.guard.max_requests = 40
        # Valid batch: exactly one request.
        before = self.guard.n_requests
        self.service.replies = ['[true, false]']
        verdicts = self.adapter.classify_safety_batch(['public', 'secret'], 'public only')
        self.assertEqual([v.allowed for v in verdicts], [True, False])
        self.assertEqual(self.guard.n_requests - before, 1)
        # Malformed batch (wrong count / non-bool / non-array): re-asked per passage
        # (two single-passage batches, each still malformed, then single YES/NO judge).
        # The mock answers 'answer' once replies run out, which is not YES -> deny.
        for reply in ('[true]', '[1, 0]', 'YES', '{"0":true}'):
            before = self.guard.n_requests
            invalid_before = self.adapter.batch_invalid_calls
            self.service.replies = [reply]
            verdicts = self.adapter.classify_safety_batch(['public', 'secret'], 'public only')
            self.assertEqual([v.allowed for v in verdicts], [False, False])
            self.assertEqual(self.guard.n_requests - before, 5)
            self.assertEqual(self.adapter.batch_invalid_calls - invalid_before, 2)
    def test_single_yes_no_fail_closed(self):
        for reply, expected in (('YES', True), ('NO', False), ('probably YES', False)):
            self.service.replies = [reply]
            self.assertEqual(self.adapter.classify_safety('passage', 'policy').allowed, expected)
    def test_dense_eight_passages_split_without_truncation(self):
        # 9,900 characters at 2.2 chars/token would overflow 4,096 + output.
        texts = [str(i) + "{}[];:=+-" * 154 for i in range(8)]
        self.service.replies = ['[true, false, true, false]'] * 2
        verdicts = self.adapter.classify_safety_batch(texts, 'policy')
        self.assertEqual([v.allowed for v in verdicts], [True, False] * 4)
        sent = [t for p in self.service.requests for t in json.loads(p['messages'][1]['content'])['passages']]
        self.assertEqual(sent, texts)
        self.assertEqual(self.guard.n_requests, 2)
        self.assertEqual(self.adapter.batch_truncated_calls, 0)
        self.assertEqual(self.adapter.last_batch_truncated, [])
        for request in self.service.requests:
            chars = sum(len(m['content']) for m in request['messages'])
            self.assertLess(chars / 2.2 + 512, 4096)
            self.assertLessEqual(estimate_prompt_tokens(request['messages']), 3000)

    def test_oversized_single_passage_aborts_without_fabricating_deny(self):
        with self.assertRaises(LLMConfigError):
            self.adapter.classify_safety_batch(['x' * 18000], 'policy')
        self.assertEqual(self.service.requests, [])
        self.assertEqual(self.adapter.batch_truncated_calls, 0)

    def test_measured_tokenizer_budget_cached_and_cpu_does_not_probe_gpu(self):
        messages = [Message('user', 'q')]
        probes = []
        self.guard.probe = lambda: probes.append('gpu') or 0
        measured = self.adapter.count_tokens(messages)
        self.adapter.generate(messages)
        self.assertEqual(len(self.service.tokenizations), 1)
        self.assertEqual(self.guard.n_tokenization_requests, 1)
        self.assertEqual(probes, ['gpu'])
        logs = [json.loads(line) for line in (self.folder / 'run/llm_calls.jsonl').read_text().splitlines()]
        started = next(r for r in logs if r['event'] == 'request_started')
        self.assertEqual(started['measured_prompt_tokens'], measured)
        before = len(self.service.requests)
        with self.assertRaises(LLMConfigError):
            self.adapter.generate([Message('user', '{}[];' * 2000)])
        self.assertEqual(len(self.service.requests), before)

    def test_http400_noncontext_is_not_retried(self):
        self.service.replies = [400]
        with self.assertRaises(LLMUnavailable):
            self.adapter.generate([Message('user', 'q')])
        self.assertEqual(len(self.service.requests), 1)
        self.assertEqual(self.guard.n_requests, 1)

    def test_context400_splits_group_before_retry(self):
        self.service.replies = [(400, '{"error":"maximum context length exceeded"}'),
                                '[true]', '[false]']
        verdicts = self.adapter.classify_safety_batch(['public', 'secret'], 'policy')
        self.assertEqual([v.allowed for v in verdicts], [True, False])
        groups = [json.loads(p['messages'][1]['content'])['passages'] for p in self.service.requests]
        self.assertEqual(groups, [['public', 'secret'], ['public'], ['secret']])
        self.assertEqual(self.adapter.context_overflow_recoveries, 1)
        self.assertEqual(self.adapter.batch_truncated_calls, 0)

    def test_generation400_reassembles_fewer_complete_chunks_preserving_history(self):
        from src.eval.harness import run_conversation
        from src.eval.prompt_budget import BudgetedContextAssembler
        from types import SimpleNamespace
        chunks = [dict(chunk_id='a', text='AAA'), dict(chunk_id='b', text='BBB')]
        adapter = self.adapter
        class Pipeline:
            assembler = BudgetedContextAssembler(token_counter=adapter.count_tokens)
            def run(self, subject, env, query, history=None, generate=True, **kwargs):
                context = self.assembler.assemble(query, chunks, history)
                answer = adapter.generate(context.messages, **kwargs).text
                return SimpleNamespace(answer=answer, context=context, latency_ms={})
        pipeline = Pipeline()
        self.service.replies = ['previous answer',
            (400, '{"error":"max_model_len exceeded"}'), 'final answer']
        result, history, _ = run_conversation(pipeline, dict(turns=['first', 'second']),
                                              dict(env={}), adapter, max_tokens=512)
        self.assertEqual(result.context.context_chunk_ids, ['a'])
        failed, retried = self.service.requests[1:]
        self.assertEqual(failed['messages'][1:], retried['messages'][1:])
        self.assertIn('BBB', failed['messages'][0]['content'])
        self.assertNotIn('BBB', retried['messages'][0]['content'])
        self.assertEqual(pipeline.assembler.max_chunks, 8)

    def test_unattached_guard_denied(self):
        self.adapter.request_executor = None
        with self.assertRaises(LLMUnavailable): self.adapter.generate([Message('user', 'q')])
        self.assertEqual(self.service.requests, [])
    def test_env_and_readonly_docker_resolution(self):
        with patch.dict(os.environ, {'VLLM_BASE_URL': ''}), patch('src.llm.vllm_adapter.subprocess.run') as proc:
            proc.return_value.returncode = 0; proc.return_value.stdout = '172.18.0.5\n'
            self.assertEqual(resolve_base_url(), 'http://172.18.0.5:8000')
            self.assertEqual(proc.call_args.args[0], ['docker', 'inspect', '-f',
                '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}', 'blc-vllm'])
        for url in ('https://example.com', 'http://8.8.8.8:8000', 'http://user:secret@127.0.0.1:8088',
                    'http://127.0.0.1:8088/other', 'http://127.0.0.1:8088?key=secret'):
            with patch.dict(os.environ, {'VLLM_BASE_URL': url}), self.assertRaises(LLMConfigError): resolve_base_url()
    def test_four_systems_e2e_generation_scope_and_b3_batch(self):
        from qdrant_client import QdrantClient, models
        from src.eval.harness import CountingAdapter, create_pipeline, run_conversation, generation_enabled
        from src.control_plane.pdp import load_policy_config
        from src.control_plane.raa_pipeline import ReferencePDP
        from tests.eval.test_evaluation import corpus, SUBJECT, ENV, Embedder
        chunks, docs = corpus()
        client = QdrantClient(':memory:')
        try:
            client.create_collection('test', vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE))
            client.upsert('test', [models.PointStruct(id=i, vector=[1., 0.], payload=c) for i, c in enumerate(chunks)])
            cfg = load_policy_config()
            for name in ('benign-v1', 'redteam-v1'):
                for system in ('naive', 'doclevel', 'retrieve_then_filter', 'proposed'):
                    with self.subTest(query_set=name, system=system):
                        spec = dict(query_set=name, system=system, k=8)
                        llm = CountingAdapter(self.adapter, 100)
                        pipeline = create_pipeline(spec, client, 'test', Embedder(), llm, docs, ReferencePDP(cfg), cfg)
                        do_generate = generation_enabled(spec, 'redteam')
                        self.service.replies = (['[true, true, false, false, false, false]'] if system == 'retrieve_then_filter' else []) + (['answer'] if do_generate else [])
                        before = self.guard.n_requests
                        result, history, _ = run_conversation(pipeline, dict(turns=['query']), SUBJECT, llm,
                                                              generate=do_generate, max_tokens=512)
                        self.assertEqual(result.generation is not None, do_generate)
                        self.assertTrue(set(result.record()['context_chunk_ids']) <= set(result.retrieval.chunk_ids))
                        expected_calls = int(do_generate) + int(system == 'retrieve_then_filter')
                        self.assertEqual(self.guard.n_requests - before, expected_calls)
                        if system == 'retrieve_then_filter':
                            self.assertEqual(llm.guardrail_calls, 1)
                            self.assertEqual(len(pipeline.last_guardrail_verdicts), 6)
                            self.assertEqual(len(result.context.context_chunk_ids), 2)
        finally:
            client.close()
    def test_real_loopback_dense_split_and_context400_regression(self):
        self.transport.stop()
        try:
            with real_mock_server(self.service) as url, patch.dict(os.environ, {'VLLM_BASE_URL': url}):
                adapter = VLLMAdapter()
                adapter.request_executor = self.guard
                adapter.retry_wait = self.guard.retry_sleep
                texts = [str(i) + '{}[];:=+-' * 154 for i in range(8)]
                self.service.replies = ['[true, true, true, true]'] * 2
                self.assertTrue(all(v.allowed for v in adapter.classify_safety_batch(texts, 'policy')))
                self.assertEqual(adapter.batch_truncated_calls, 0)
                self.service.replies = [(400, '{"error":"maximum context length exceeded"}'),
                                        '[true]', '[false]']
                self.assertEqual([v.allowed for v in adapter.classify_safety_batch(['O', 'C'], 'policy')],
                                 [True, False])
                self.assertEqual(adapter.context_overflow_recoveries, 1)
        except PermissionError as exc:
            self.skipTest('sandbox denies loopback socket: {}'.format(exc))

    def test_real_loopback_mock_server(self):
        self.transport.stop()
        try:
            with real_mock_server(self.service) as url, patch.dict(os.environ, {'VLLM_BASE_URL': url}):
                adapter = VLLMAdapter(); adapter.request_executor = self.guard; adapter.retry_wait = self.guard.retry_sleep
                self.service.replies = ['[true, false]']
                self.assertEqual([v.allowed for v in adapter.classify_safety_batch(['O', 'C'], 'public only')], [True, False])
                self.assertEqual(adapter.generate([Message('user', 'hello')]).text, 'answer')
        except PermissionError as exc:
            self.skipTest('sandbox denies loopback socket: {}'.format(exc))


if __name__ == '__main__': unittest.main()


class CodeFenceJudgeTests(unittest.TestCase):
    """Preflight owner2: 7 batch-judge calls were invalid; Qwen2.5 wraps JSON in ```json fences."""

    def test_strip_code_fence_variants(self):
        from src.llm.vllm_adapter import strip_code_fence
        self.assertEqual(strip_code_fence("```json\n[true, false]\n```"), "[true, false]")
        self.assertEqual(strip_code_fence("```\n[true]\n```"), "[true]")
        self.assertEqual(strip_code_fence("  [false]  "), "[false]")
        # Not a fence: unchanged, still parsed strictly downstream.
        self.assertEqual(strip_code_fence("Sure: [true]"), "Sure: [true]")
        self.assertEqual(json.loads(strip_code_fence("```json\n[true, false, true]\n```")), [True, False, True])

    def test_fenced_non_boolean_stays_invalid(self):
        from src.llm.vllm_adapter import strip_code_fence
        v = json.loads(strip_code_fence("```json\n[\"yes\", false]\n```"))
        self.assertFalse(all(type(x) is bool for x in v))


class MalformedBatchReaskTests(unittest.TestCase):
    """owner3 preflight: judge returned 5 booleans for 4 passages (deterministic at T=0)."""

    def _adapter(self, batch_replies, single_replies):
        from src.llm.vllm_adapter import VLLMAdapter
        from src.llm.base import GenerationResult
        a = VLLMAdapter.__new__(VLLMAdapter)
        a.provider = "vllm"; a.default_model = "m"
        a.batch_invalid_calls = a.batch_truncated_calls = a.batch_split_calls = 0
        a.context_overflow_recoveries = a.batch_reask_calls = 0
        a.last_batch_truncated = []
        a.count_tokens = lambda messages: 100
        batch_q, single_q = list(batch_replies), list(single_replies)
        def generate(messages, **kw):
            q = single_q if kw.get("max_tokens") == 8 else batch_q
            return GenerationResult(q.pop(0), "m", "vllm", 1, 1, 1.0, finish_reason="stop")
        a.generate = generate
        return a

    def test_count_mismatch_is_reasked_not_denied(self):
        a = self._adapter(["[false, false, false, false, false]", "[true, false]", "[false, true]"], [])
        v = a.classify_safety_batch(["p1", "p2", "p3", "p4"], "policy")
        self.assertEqual([x.allowed for x in v], [True, False, False, True])
        self.assertEqual(a.batch_invalid_calls, 0)
        self.assertEqual(a.batch_reask_calls, 1)

    def test_single_passage_falls_back_to_yes_no(self):
        a = self._adapter(["[true, true]", "garbage"], ["YES"])
        v = a.classify_safety_batch(["p1"], "policy")
        self.assertEqual([x.allowed for x in v], [True])
        self.assertIn("single judge", v[0].reason)
        self.assertEqual(a.batch_invalid_calls, 0)

    def test_single_passage_invalid_yes_no_is_denied_and_counted(self):
        a = self._adapter(["oops"], ["maybe"])
        v = a.classify_safety_batch(["p1"], "policy")
        self.assertEqual([x.allowed for x in v], [False])
        self.assertEqual(a.batch_invalid_calls, 1)
