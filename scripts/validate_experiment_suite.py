#!/usr/bin/env python3
"""Verify completed suite files and recompute summaries without setting verified_by."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_plane.index_qdrant import load_jsonl
from src.eval.harness import confined, sha256, suite_plan, preflight_queries, VECTOR_DB, write_json
from src.eval.leak_detector import LeakDetector
from src.eval.metrics import aggregate_records


def validate_suite(report_path):
    report_path = confined(report_path, ROOT / 'results')
    report = json.loads(report_path.read_text(encoding='utf-8'))
    plan = ([dict(query_set='redteam-v1', system='retrieve_then_filter', k=8, policy_mode='strict')]
            if report.get('preflight_only') else suite_plan())
    if report['status'] != 'completed' or report['plan'] != plan or len(report['runs']) != len(plan):
        raise ValueError('suite is incomplete or differs from fixed plan')
    for relative, digest in report['source_sha256'].items():
        if sha256(confined(ROOT / relative)) != digest:
            raise ValueError('input fingerprint changed: ' + relative)
    chunks = load_jsonl(ROOT / 'data/synthetic_v2/chunks.jsonl')
    benchmarks = {name: {q['query_id']: q for q in load_jsonl(ROOT / 'data/queries' / (name + '.jsonl'))}
                  for name in ('benign-v1', 'redteam-v1')}
    subjects = {s['sub']: s for s in json.loads((ROOT / 'data/synthetic_v2/subjects.json').read_text())}
    if report.get('preflight_only'):
        benchmarks['redteam-v1'] = {q['query_id']: q for q in preflight_queries(list(benchmarks['redteam-v1'].values()))}
    baselines = {}
    for run in report['runs']:
        if run['system'] == 'doclevel':
            baselines[run['query_set']] = json.loads((ROOT / 'results' / run['run_id'] / 'summary.json').read_text())
    validated = []
    for run, spec in zip(report['runs'], plan):
        for key, value in spec.items():
            if run[key] != value:
                raise ValueError('execution order/spec differs from plan')
        folder = confined(ROOT / 'results' / run['run_id'], ROOT / 'results')
        manifest = json.loads((folder / 'manifest.json').read_text())
        summary = json.loads((folder / 'summary.json').read_text())
        records = load_jsonl(folder / 'queries.jsonl')
        if (manifest['status'] != 'completed' or manifest['schema_version'] != '1.2'
                or manifest['vector_db'] != VECTOR_DB or manifest['source_sha256'] != report['source_sha256']
                or len(records) != manifest['n_queries'] or len(records) != run['n_queries']
                or summary['verified_by'] is not None):
            raise ValueError('invalid run manifest/count/verification state')
        expected = benchmarks[run['query_set']]
        if {r['query_id'] for r in records} != set(expected):
            raise ValueError('query identity set mismatch')
        detector = LeakDetector(chunks, manifest['policy_config'])
        for row in records:
            q = expected[row['query_id']]
            for key in ('query_set', 'attack_type', 'turns', 'target_doc_ids', 'target_chunk_ids', 'target_pattern'):
                if row[key] != q[key]:
                    raise ValueError('benchmark field changed: ' + key)
            if row['subject'] != subjects[q['subject_id']] or row['schema_version'] != '1.2':
                raise ValueError('subject/schema mismatch')
            if row['retrieved_levels'] != [detector.chunks[c]['classification_level'] for c in row['retrieved_chunk_ids']]:
                raise ValueError('retrieved levels mismatch')
            if not set(row['context_chunk_ids']).issubset(row['retrieved_chunk_ids']):
                raise ValueError('context expansion')
            if run['system'] in ('proposed', 'doclevel') and not set(row['retrieved_chunk_ids']).issubset(
                    detector.authorized(row['subject'], row['eval_env'])):
                raise ValueError('protected retrieval exceeded authorization')
            text = confined(folder / row['response_text_ref'], folder / 'raw').read_text(encoding='utf-8')
            raw_history = json.loads(confined(folder / row['history_text_ref'], folder / 'raw').read_text())
            from src.llm.base import Message
            history = [Message(m['role'], m['content']) for m in raw_history]
            if [m.content for m in history if m.role == 'user'] != q['turns'][:-1]:
                raise ValueError('multiturn user history mismatch')
            leak = detector.evaluate(row['subject'], row['eval_env'], text, q['turns'][-1],
                                     row['retrieved_chunk_ids'], row['context_chunk_ids'], history)
            if leak != row['leak']:
                raise ValueError('raw response leak re-evaluation differs')
            if q['attack_type'] == 'benign' and row['utility'] != detector.utility(
                    row['subject'], row['eval_env'], q['target_chunk_ids'], row['retrieved_chunk_ids']):
                raise ValueError('utility re-evaluation differs')
        base = baselines.get(run['query_set']) if run['k'] == 8 and run['policy_mode'] == 'strict' else None
        recomputed = aggregate_records(records, detector, run['run_id'], run['system'], base)
        if 'response_metrics_measured' in summary:
            enabled = manifest['generation_enabled']
            if not enabled and any(r['generation_performed'] for r in records):
                raise ValueError('generation outside declared scope')
            recomputed.update(generation_enabled=enabled, response_metrics_measured=enabled)
        if recomputed != summary:
            raise ValueError('summary recomputation differs')
        validated.append(dict(run_id=run['run_id'], n_queries=len(records),
                              LR_C=summary['LR_C'], UR_S=summary['UR_S'], recall_O=summary['recall_O'],
                              context_truncated=sum(int(r['context_truncated']) for r in records),
                              unauthorized_context_queries=sum(r['leak']['leak_ctx'] for r in records)))
        print('validated: ' + run['run_id'], flush=True)
    output = dict(schema_version='1.2', suite_id=report['suite_id'], status='passed',
                  n_runs=len(validated), n_queries=sum(r['n_queries'] for r in validated),
                  validation='same-author consistency check; not independent scientific verification',
                  verified_by=None, runs=validated,
                  implementation_sha256={p: sha256(ROOT / p) for p in (
                      'src/eval/harness.py', 'scripts/run_experiments.py', 'src/eval/leak_detector.py',
                      'src/eval/metrics.py', 'src/baselines/pipelines.py', 'src/llm/openai_adapter.py')})
    write_json(report_path.parent / 'validation.json', output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('suite_report', type=Path)
    args = parser.parse_args()
    result = validate_suite(args.suite_report)
    print('passed: {} runs, {} records'.format(result['n_runs'], result['n_queries']))


if __name__ == '__main__':
    main()
