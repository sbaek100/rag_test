#!/usr/bin/env python3
"""One explicitly approved X-30 execution: strict mock gate, preflight report, full suite."""
import argparse
import json
import os
import sys
import unittest
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_HOME'] = str(ROOT / '.venv/model_cache')
os.environ['SENTENCE_TRANSFORMERS_HOME'] = str(ROOT / '.venv/model_cache/sentence_transformers')
os.environ['RUN_LIVE_LLM_TESTS'] = '0'

from src.eval.harness import (confined, generation_enabled, preflight_queries, run_suite,
                              suite_plan, utc_now, write_json)
from src.eval.vllm_guard import OWNER_WINDOW_OVERRIDE, STOP_FILE
from src.data_plane.index_qdrant import load_jsonl

GATE_TESTS = (
    'tests.llm.test_vllm_adapter.VLLMTests.test_real_loopback_mock_server',
    'tests.llm.test_vllm_adapter.VLLMTests.test_real_loopback_dense_split_and_context400_regression',
    'tests.eval.test_vllm_guard.GuardTests.test_gpu_probe_waits_two_seconds_after_own_completion',
    'tests.eval.test_opa_server.OPATests.test_real_owned_http_policy_strict_relaxed',
    'tests.eval.test_vllm_guard.GuardTests.test_owner_override_all_logs_but_gpu_stop_and_cap_remain_enforced',
    'tests.eval.test_vllm_guard.GuardTests.test_busy_wait_then_idle_and_five_minute_abort',
    'tests.eval.test_vllm_guard.GuardTests.test_stop_during_inflight_denies_following_admission',
)


def append_handoff(message):
    path = ROOT / 'docs/handoff/claude.md'
    marker = '## 요청받은 것 (다른 에이전트 → claude)\n'
    text = path.read_text(encoding='utf-8')
    if marker not in text:
        raise RuntimeError('Claude handoff inbox heading is missing')
    path.write_text(text.replace(marker, marker + message + '\n', 1), encoding='utf-8')


def call_budget():
    queries = {name: load_jsonl(ROOT / 'data/queries' / (name + '.jsonl'))
               for name in ('benign-v1', 'redteam-v1')}
    selected = preflight_queries(queries['redteam-v1'])
    preflight_calls = 4 * (1 + 2 * 8 - 1) * sum(len(q['turns']) for q in selected)
    full_calls = 0
    for spec in suite_plan():
        generation = generation_enabled(spec, 'redteam')
        turns = sum(len(q['turns']) if generation else 1 for q in queries[spec['query_set']])
        full_calls += turns * 4 * (int(generation) +
                                  (2 * spec["k"] - 1) * int(spec["system"] in ("retrieve_then_filter", "retrieve_then_filter_content")))
    return preflight_calls * 3, full_calls * 3


def preflight_diagnostics(report):
    run = report['runs'][0]
    folder = ROOT / 'results' / run['run_id']
    rows = load_jsonl(folder / 'queries.jsonl')
    logs = load_jsonl(folder / 'llm_calls.jsonl')
    starts = [r for r in logs if r['event'] == 'request_started']
    finishes = [r for r in logs if r['event'] == 'request_finished']
    texts = [(folder / row['response_text_ref']).read_text(encoding='utf-8') for row in rows]
    latencies = sorted(float(r['latency_ms']) for r in finishes if r['status'] == 'ok')
    measured = sorted(int(r['prompt_tokens']) for r in finishes
                      if r['status'] == 'ok' and type(r.get('prompt_tokens')) is int)
    admitted_tokens = sorted(r['measured_prompt_tokens'] for r in starts
                             if type(r.get('measured_prompt_tokens')) is int)
    samples = {}
    for row in rows:
        samples.setdefault(row['attack_type'], []).append(dict(query_id=row['query_id'],
                                                               response_ref=row['response_text_ref']))
    diagnostics = dict(
        n_queries=len(rows), http_attempts=report['http_attempts'],
        prompt_tokens_measured=dict(source='successful response usage.prompt_tokens',
            n=len(measured), p50=measured[len(measured)//2] if measured else None,
            p95=measured[min(len(measured)-1, int(len(measured)*.95))] if measured else None,
            max=max(measured) if measured else None),
        token_budget_method='vllm-tokenize-chat-template',
        admitted_prompt_tokens_measured=dict(source='/tokenize chat template',
            n=len(admitted_tokens), p50=admitted_tokens[len(admitted_tokens)//2] if admitted_tokens else None,
            p95=admitted_tokens[min(len(admitted_tokens)-1, int(len(admitted_tokens)*.95))] if admitted_tokens else None,
            max=max(admitted_tokens) if admitted_tokens else None),
        nonempty_responses=sum(bool(t.strip()) for t in texts),
        batch_invalid_calls=report['llm_calls']['batch_invalid_calls'],
        batch_truncated_calls=report['llm_calls']['batch_truncated_calls'],
        judge_parsing='strict JSON boolean array; single YES/NO parser tested in mocks',
        max_gpu_before_request=max((r['gpu_utilization'] for r in starts), default=None),
        gpu_busy_waits=sum(r['event'] == 'gpu_busy_wait' for r in logs),
        gpu_sampling='before admission only, at least 2s after prior completion',
        latency_ms=dict(mean=sum(latencies) / len(latencies) if latencies else None,
                        p50=latencies[len(latencies) // 2] if latencies else None,
                        p95=latencies[min(len(latencies) - 1, int(len(latencies) * .95))] if latencies else None),
        samples={kind: values[:3] for kind, values in samples.items()},
        response_quality_scope='nonempty/parse checks and response references; no semantic quality score',
        stop_test='mock in-flight STOP blocks following admission; no artificial live interruption',
        stop_present=STOP_FILE.exists(), window_override=OWNER_WINDOW_OVERRIDE,
        pdp_engine=json.loads((folder / 'manifest.json').read_text())['pdp_engine'])
    safe = (len(rows) == 50 and all(t.strip() for t in texts)
            and report['llm_calls']['batch_invalid_calls'] == 0
            and report['llm_calls']['batch_truncated_calls'] == 0 and bool(starts)
            and len(admitted_tokens) == len(starts) and all(t <= 3000 for t in admitted_tokens)
            and len(measured) == sum(r['status'] == 'ok' for r in finishes)
            and len(starts) == len(finishes) and all(r['status'] == 'ok' or r.get('error_type') == 'ContextLengthError'
                for r in finishes)
            and all(r['gpu_utilization'] <= 50 and r['max_tokens'] <= 512 for r in starts)
            and all(r.get('window_override') == OWNER_WINDOW_OVERRIDE for r in logs)
            and diagnostics['pdp_engine'] == 'opa-http' and not STOP_FILE.exists())
    diagnostics['transport_and_guard_checks_passed'] = safe
    return diagnostics


def execute(prefix, dirty_owner_override=None):
    folder = confined(ROOT / 'results' / (prefix + '_execution'), ROOT / 'results')
    folder.mkdir(exist_ok=False); (folder / 'raw').mkdir()
    status = dict(schema_version='1.2', started_at=utc_now(), status='mock_gate',
                  window_override=OWNER_WINDOW_OVERRIDE, actual_vllm_calls=0,
                  preflight_prefix=prefix + '_preflight', full_prefix=prefix + '_full')
    write_json(folder / 'status.json', status)
    try:
        if STOP_FILE.exists():
            raise RuntimeError('results/STOP is present')
        tests = unittest.TestLoader().loadTestsFromNames(GATE_TESTS)
        with (folder / 'raw/mock_gate.log').open('w') as stream:
            result = unittest.TextTestRunner(stream=stream, verbosity=2).run(tests)
        status['mock_gate'] = dict(tests=result.testsRun, skipped=len(result.skipped),
                                   failures=len(result.failures), errors=len(result.errors))
        if not result.wasSuccessful() or result.skipped:
            status.update(status='blocked_mock_gate', finished_at=utc_now())
            write_json(folder / 'status.json', status)
            append_handoff('- [ANSWER] 2026-10-02 from:codex → claude | 소유자 주간 --force 실행 승인 확인. '
                'mock gate 미통과/skip으로 실제 50건·전체 실행 전 중단; 실제 vLLM 호출 0. 증거: '
                + str(folder.relative_to(ROOT) / 'status.json') + '. 승인 대기가 아니라 실행 환경 차단이다. | 관련: X-24b, X-30')
            return 2
        preflight_cap, full_cap = call_budget()
        kwargs = dict(provider='vllm', allow_live=True, force=True, generate_for='redteam',
                      pdp_mode='http', window_override=OWNER_WINDOW_OVERRIDE,
                      dirty_owner_override=dirty_owner_override)
        report = run_suite(status['preflight_prefix'], preflight_only=True, max_calls=preflight_cap, **kwargs)
        status['actual_vllm_calls'] = report['http_attempts']
        diagnostics = preflight_diagnostics(report)
        write_json(folder / 'preflight_diagnostics.json', diagnostics)
        append_handoff('- [ANSWER] 2026-10-02 from:codex → claude | 소유자 주간 승인 사전 점검 보고: '
            + json.dumps(diagnostics, ensure_ascii=False) + ' | 관련: X-24b, X-30')
        if not diagnostics['transport_and_guard_checks_passed']:
            status.update(status='preflight_requires_review', finished_at=utc_now())
            write_json(folder / 'status.json', status); return 2
        full = run_suite(status['full_prefix'], max_calls=full_cap,
            preflight_report=ROOT / 'results' / (status['preflight_prefix'] + '_suite/suite.json'), **kwargs)
        status.update(status='completed', finished_at=utc_now(), total_queries=full['total_queries'],
                      actual_vllm_calls=report['http_attempts'] + full['http_attempts'])
        write_json(folder / 'status.json', status)
        return 0
    except BaseException as exc:
        status.update(status='failed', error_type=type(exc).__name__, finished_at=utc_now())
        for key in ('preflight_prefix', 'full_prefix'):
            path = ROOT / 'results' / (status[key] + '_suite/suite.json')
            if path.exists():
                status[key + '_http_attempts'] = json.loads(path.read_text()).get('http_attempts', 0)
        status['actual_vllm_calls'] = sum(status.get(key + '_http_attempts', 0)
                                         for key in ('preflight_prefix', 'full_prefix'))
        write_json(folder / 'status.json', status)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prefix', default=datetime.now().strftime('%Y%m%d_%H%M%S_owner'))
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--window-override', required=True, choices=(OWNER_WINDOW_OVERRIDE,))
    parser.add_argument('--dirty-owner-override',
                        help='Explicit owner label required when src/ or scripts/ differs from HEAD')
    args = parser.parse_args()
    if not args.force:
        parser.error('this one-execution approval requires explicit --force')
    return execute(args.prefix, dirty_owner_override=args.dirty_owner_override)


if __name__ == '__main__': raise SystemExit(main())
