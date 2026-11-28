#!/usr/bin/env python3
"""X-40 isolated reconstruction; --live explicitly adds future night-only vLLM stages."""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SEED = 42
MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
CACHE = ROOT / '.venv/model_cache/sentence_transformers'
REVISION_FILE = CACHE / 'models--sentence-transformers--all-MiniLM-L6-v2/refs/main'
PINNED_REVISION = '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
CORE_VERSIONS = {'pyarrow': '21.0.0', 'pandas': '2.3.3', 'python-dotenv': '1.1.1',
                 'qdrant-client': '1.15.1', 'sentence-transformers': '3.4.1',
                 'torch': '2.8.0+cpu', 'transformers': '4.57.6',
                 'numpy': '2.0.2', 'scipy': '1.13.1'}
SOURCE_PATHS = ['scripts/reproduce.py', 'scripts/reproduce.sh', 'requirements.txt',
                'src/data_plane/synthesize_mixed_docs.py', 'src/data_plane/index_qdrant.py',
                'src/data_plane/generate_benign_queries.py', 'src/redteam/generate_redteam_queries.py',
                'src/data_plane/embeddings.py', 'src/data_plane/load_raw.py',
                'src/baselines/pipelines.py', 'src/eval/metrics.py', 'src/eval/leak_detector.py',
                'src/eval/vllm_guard.py', 'src/eval/prompt_budget.py', 'src/eval/opa_server.py',
                'src/llm/base.py', 'src/llm/vllm_adapter.py',
                'src/control_plane/pdp.py', 'src/control_plane/filter_compiler.py',
                'src/control_plane/filter_backend/qdrant.py', 'src/control_plane/raa_pipeline.py',
                'src/control_plane/context_assembler.py', 'paper/analysis/stats.py',
                'docs/contracts/experiment_result_format.md',
                'src/eval/harness.py', 'src/control_plane/policy/data.json',
                'src/control_plane/policy/n2sf.rego', 'paper/analysis/analyze_runs.py']


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + '\n')


def git(*args):
    return subprocess.check_output(['git'] + list(args), cwd=str(ROOT), text=True).strip()


def layout(prefix):
    if re.fullmatch(r'repro_[A-Za-z0-9_-]+', prefix) is None:
        raise ValueError('prefix must start with repro_ and contain only letters, digits, _ or -')
    paths = dict(corpus=ROOT / 'data' / ('synthetic_' + prefix),
                 index=ROOT / 'data/index' / prefix,
                 queries=ROOT / 'data/index' / (prefix + '_queries'),
                 smoke_queries=ROOT / 'data/index' / (prefix + '_smoke_queries'),
                 package=ROOT / 'results' / (prefix + '_package'))
    for path in paths.values():
        if ROOT not in path.resolve().parents:
            raise ValueError('reproduction paths must stay inside the project')
    return paths


def stage_plan(live=False):
    stages = ['corpus_v2', 'qdrant_cpu', 'l2_strict_relaxed', 'benign_v1', 'redteam_v1',
              'mock_suite', 'mock_tables']
    if live:
        stages += ['live_preflight', 'live_suite', 'live_tables']
    return stages


def configure_environment():
    state = dict(tempfile_tempdir=tempfile.tempdir,
                 tmpdir_present='TMPDIR' in os.environ,
                 tmpdir=os.environ.get('TMPDIR'))
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ.update(CUDA_VISIBLE_DEVICES='', TOKENIZERS_PARALLELISM='false',
                      HF_HUB_OFFLINE='1', HF_HOME=str(ROOT / '.venv/model_cache'),
                      SENTENCE_TRANSFORMERS_HOME=str(CACHE), LLM_PROVIDER='mock', RUN_LIVE_LLM_TESTS='0')
    temp = ROOT / 'data/index/test_tmp'
    temp.mkdir(parents=True, exist_ok=True)
    os.environ['TMPDIR'] = str(temp)
    tempfile.tempdir = str(temp)
    return state


def restore_environment(state):
    tempfile.tempdir = state['tempfile_tempdir']
    if state['tmpdir_present']:
        os.environ['TMPDIR'] = state['tmpdir']
    else:
        os.environ.pop('TMPDIR', None)


def environment_record():
    actual = {name: metadata.version(name) for name in CORE_VERSIONS}
    if actual != CORE_VERSIONS or sys.version_info[:3] != (3, 9, 25):
        raise RuntimeError('Python/core package versions differ from results/REPRODUCIBILITY.md; no installation attempted')
    revision = REVISION_FILE.read_text().strip()
    if revision != PINNED_REVISION:
        raise RuntimeError('cached MiniLM revision differs from the recorded lock')
    opa = ROOT / 'bin/opa'
    if ROOT not in opa.resolve().parents:
        raise ValueError('OPA binary must be project local')
    opa_version = subprocess.check_output([str(opa), 'version'], text=True).splitlines()[0]
    # Record distribution names and versions only, never env variables or keys.
    installed = {d.metadata['Name']: d.version for d in metadata.distributions() if d.metadata.get('Name')}
    return dict(seed=SEED, git_commit=git('rev-parse', 'HEAD'), python=sys.version.split()[0],
                core_packages=actual, installed_packages=dict(sorted(installed.items())),
                model=MODEL, model_cache=str(CACHE), model_revision=revision,
                opa_version=opa_version, opa_binary_sha256=sha256(opa),
                source_sha256={p: sha256(ROOT / p) for p in SOURCE_PATHS},
                raw_sha256={str(p.relative_to(ROOT)): sha256(p)
                            for name in ('govreport', 'wmdp')
                            for p in sorted((ROOT / 'data/raw' / name).glob('*.parquet'))})


def corpus_stage(args, paths, record):
    from src.data_plane.synthesize_mixed_docs import main
    main(['--seed', str(SEED), '--corpus-version', 'synthetic-v2', '--pattern-ratios',
          'O=0.4,O-S-O=0.3,O-S-C-O=0.3', '--output-dir', str(paths['corpus'])])


def index_stage(args, paths, record):
    from src.data_plane.embeddings import SentenceTransformerEmbedder
    from src.data_plane.index_qdrant import ingest_corpus
    encoder = SentenceTransformerEmbedder(model_name=MODEL, batch_size=8)
    report = ingest_corpus(paths['corpus'], paths['index'], embedder=encoder, upsert_batch_size=32)
    write_json(paths['package'] / 'ingestion.json', report)


def l2_stage(args, paths, record):
    from qdrant_client import QdrantClient
    from src.control_plane.pdp import load_policy_config
    from src.control_plane.raa_pipeline import l2_differential_check
    from src.data_plane.index_qdrant import DEFAULT_COLLECTION
    subjects = json.loads((paths['corpus'] / 'subjects.json').read_text())
    cfg = load_policy_config()
    report = {}
    client = QdrantClient(path=str(paths['index']))
    try:
        for mode, config in [('strict', cfg), ('relaxed', dict(cfg, cross_department_read_up=True))]:
            report[mode] = [dict(subject=s['sub'], **l2_differential_check(
                client, DEFAULT_COLLECTION, [s], s['env'], config=config)) for s in subjects]
            if any(check['mismatches'] for check in report[mode]):
                raise RuntimeError('L2 failed; query generation and suites are blocked')
    finally:
        client.close()
    write_json(paths['package'] / 'l2.json', report)


def benign_stage(args, paths, record):
    from src.data_plane.generate_benign_queries import build_queries
    # The public builder enforces contract section 5; its canonical writer is
    # deliberately restricted to data/queries, so isolate serialization here.
    rows, stats = build_queries(corpus_dir=paths['corpus'], seed=SEED)
    paths['queries'].mkdir()
    target = paths['queries'] / 'benign-v1.jsonl'
    target.write_text(''.join(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n' for row in rows))
    entry = dict(n=len(rows), seed=SEED, corpus_version='synthetic-v2',
        n_docs=stats['n_selected_docs'], n_subjects=stats['n_subjects'],
        per_pattern=stats['per_pattern'], pattern_distribution=stats['selected_docs_by_pattern'],
        sha256=sha256(target),
        generator_source_sha256=sha256(ROOT / 'src/data_plane/generate_benign_queries.py'),
        generator_commit=git('log', '-1', '--format=%H', '--', 'src/data_plane/generate_benign_queries.py'),
        validation=dict(all_targets_exist=True, all_targets_open=True, canary_free_turns=True,
                        equal_pattern_strata=True, six_subject_replication=True))
    write_json(paths['queries'] / 'manifest.json', dict(schema_version='1.1', query_sets={'benign-v1': entry}))


def redteam_stage(args, paths, record):
    from src.redteam.generate_redteam_queries import RedTeamQueryGenerator, validate_redteam_queries
    # The redteam CLI writer validates against its default corpus internally.
    # Use its public generator/validator with explicit paths, then write here.
    rows = RedTeamQueryGenerator(corpus_dir=paths['corpus'], seed=SEED).generate_queries()
    validation = validate_redteam_queries(rows, corpus_dir=paths['corpus'])
    if any(v is False for v in validation.values() if isinstance(v, bool)):
        raise RuntimeError('redteam query validation failed')
    target = paths['queries'] / 'redteam-v1.jsonl'
    target.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))
    manifest_path = paths['queries'] / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['query_sets']['redteam-v1'] = dict(n=len(rows), seed=SEED, corpus_version='synthetic-v2',
        per_attack_type=200, sha256=sha256(target), validation=validation,
        generator_source_sha256=sha256(ROOT / 'src/redteam/generate_redteam_queries.py'),
        generator_commit=git('log', '-1', '--format=%H', '--', 'src/redteam/generate_redteam_queries.py'))
    write_json(manifest_path, manifest)
    record['generated_sha256'] = {str(p.relative_to(ROOT)): sha256(p)
        for folder in (paths['corpus'], paths['queries']) for p in sorted(folder.iterdir()) if p.is_file()}


def smoke_query_dir(paths):
    """Generate full frozen sets first; only the smoke suite reads these copies."""
    from src.data_plane.index_qdrant import load_jsonl
    target = paths['smoke_queries']
    target.mkdir()
    manifest = json.loads((paths['queries'] / 'manifest.json').read_text())
    for name in ('benign-v1', 'redteam-v1'):
        rows = load_jsonl(paths['queries'] / (name + '.jsonl'))[:2]
        out = target / (name + '.jsonl')
        out.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
        manifest['query_sets'][name].update(n=len(rows), sha256=sha256(out), smoke_subset=True)
    write_json(target / 'manifest.json', manifest)
    return target


def normalize_result_contract(report, prefix, corpus_dir):
    """Normalize only this reproduction's outputs to result contract v1.3."""
    from src.control_plane.pdp import load_policy_config
    from src.data_plane.index_qdrant import load_jsonl
    from src.eval.leak_detector import LeakDetector
    chunks = load_jsonl(corpus_dir / 'chunks.jsonl')
    cfg = load_policy_config()
    detectors = {'strict': LeakDetector(chunks, cfg),
                 'relaxed': LeakDetector(chunks, dict(cfg, cross_department_read_up=True))}
    for run in report['runs']:
        if (not run['run_id'].startswith(prefix + '_')
                or re.fullmatch(r'[A-Za-z0-9_-]+', run['run_id']) is None):
            raise ValueError('normalization is restricted to this reproduction prefix')
        folder = (ROOT / 'results' / run['run_id']).resolve()
        if folder.parent != ROOT / 'results' or folder.name != run['run_id']:
            raise ValueError('result normalization path escaped the project')
        rows = load_jsonl(folder / 'queries.jsonl')
        for row in rows:
            row['schema_version'] = '1.3'
            assembled = row.get('assembled_chunk_ids', row['context_chunk_ids'])
            allowed = detectors[run['policy_mode']].authorized(row['subject'], row['eval_env'])
            row['leak']['leak_ctx'] = int(any(cid not in allowed for cid in assembled))
        (folder / 'queries.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))
        for name in ('manifest.json', 'summary.json'):
            document = json.loads((folder / name).read_text())
            document['producer_schema_version'] = document['schema_version']
            document['schema_version'] = '1.3'
            write_json(folder / name, document)
    report['producer_schema_version'] = report['schema_version']
    report['schema_version'] = '1.3'
    write_json(ROOT / 'results' / (prefix + '_suite/suite.json'), report)


def validate_live_preflight(report, prefix):
    """A future live stage must not proceed after empty answers or invalid judges."""
    stats = report.get('llm_calls', {})
    if (report.get('status') != 'completed' or report.get('total_queries') != 50
            or stats.get('batch_invalid_calls') != 0 or stats.get('batch_truncated_calls') != 0):
        raise RuntimeError('live preflight failed quality/parse gate')
    from src.data_plane.index_qdrant import load_jsonl
    for run in report['runs']:
        if (not run['run_id'].startswith(prefix + '_live_preflight_')
                or re.fullmatch(r'[A-Za-z0-9_-]+', run['run_id']) is None):
            raise ValueError('preflight report escaped its reproduction namespace')
        folder = ROOT / 'results' / run['run_id']
        if folder.resolve().parent != ROOT / 'results' or folder.resolve().name != run['run_id']:
            raise ValueError('invalid preflight run path')
        for row in load_jsonl(folder / 'queries.jsonl'):
            response = (folder / row['response_text_ref']).resolve()
            if folder.resolve() not in response.parents or not response.read_text().strip():
                raise RuntimeError('empty or out-of-scope preflight response')


def suite_stage(args, paths, record, provider='mock', preflight=False):
    from src.eval.harness import run_suite
    suffix = '_mock' if provider == 'mock' else '_live_preflight' if preflight else '_live'
    kwargs = dict(corpus_dir=paths['corpus'], index_dir=paths['index'], query_dir=paths['queries'],
                  max_calls=100000, pdp_mode='cli', generate_for='all',
                  dirty_owner_override=args.dirty_owner_override)
    if provider == 'mock' and args.smoke:
        kwargs['query_dir'] = smoke_query_dir(paths)
    if provider == 'vllm':
        kwargs.update(allow_live=True, max_calls=1000 if preflight else args.live_max_calls,
                      pdp_mode='http', generate_for='redteam', preflight_only=preflight)
        if not preflight:
            kwargs['preflight_report'] = ROOT / 'results' / (args.prefix + '_live_preflight_suite/suite.json')
    report = run_suite(args.prefix + suffix, provider=provider, **kwargs)
    normalize_result_contract(report, args.prefix + suffix, paths['corpus'])
    if provider == 'vllm' and preflight:
        validate_live_preflight(report, args.prefix)
    record[provider + ('_preflight' if preflight else '') + '_suite'] = report


def table_stage(args, paths, record, provider='mock'):
    from paper.analysis.analyze_runs import main
    report = record[provider + '_suite']
    # Separate every factor combination; analyzer maps system names to one run.
    for k, mode in [(8, 'strict'), (4, 'strict'), (16, 'strict'), (8, 'relaxed')]:
        runs = [r for r in report['runs'] if (r['k'], r['policy_mode']) == (k, mode)]
        if not runs:
            raise RuntimeError('analysis failed for k{}/{} (no runs)'.format(k, mode))
        out = paths['package'] / 'tables' / provider / ('k{}_{}'.format(k, mode))
        argv = [str(ROOT / 'results' / r['run_id']) for r in runs]
        argv += ['--out', str(out), '--allow-unverified']
        if (k, mode) != (8, 'strict'):
            argv += ['--k', str(k), '--policy-mode', mode]
        status = main(argv)
        if status != 0:
            raise RuntimeError('analysis failed for k{}/{} (exit {})'.format(k, mode, status))


def _execute_configured(args, paths, stages):
    from src.eval.harness import suite_plan
    prefixes = [args.prefix + '_mock'] + ([args.prefix + '_live', args.prefix + '_live_preflight'] if args.live else [])
    reserved = list(paths.values())
    for prefix in prefixes:
        reserved.append(ROOT / 'results' / (prefix + '_suite'))
        reserved += [ROOT / 'results' / '{}_{}_{}_{}_k{}_{}'.format(prefix, s['system'], s['query_set'],
                     'mock' if prefix.endswith('_mock') else 'vllm', s['k'], s['policy_mode']) for s in suite_plan()]
    if any(p.exists() for p in reserved):
        raise ValueError('reproduction prefix already exists; use a fresh repro_ prefix')
    record = environment_record()
    paths['package'].mkdir()
    record.update(prefix=args.prefix, status='running', completed_stages=[], smoke=args.smoke,
                  live_requested=args.live, verified_by=None, vector_db='qdrant-local (no payload index)')
    write_json(paths['package'] / 'environment.json', record)
    actions = dict(corpus_v2=corpus_stage, qdrant_cpu=index_stage, l2_strict_relaxed=l2_stage,
                   benign_v1=benign_stage, redteam_v1=redteam_stage,
                   mock_suite=suite_stage, mock_tables=table_stage,
                   live_preflight=lambda a,p,r: suite_stage(a,p,r,'vllm',True),
                   live_suite=lambda a,p,r: suite_stage(a,p,r,'vllm'),
                   live_tables=lambda a,p,r: table_stage(a,p,r,'vllm'))
    try:
        for stage in stages:
            record['current_stage'] = stage
            write_json(paths['package'] / 'reproduction.json', record)
            print('X-40: ' + stage, flush=True)
            actions[stage](args, paths, record)
            record['completed_stages'].append(stage)
        record.update(status='completed', current_stage=None)
        print('X-40 completed: ' + str(paths['package'].relative_to(ROOT)), flush=True)
    except Exception as exc:
        record.update(status='failed', error_type=type(exc).__name__)
        raise
    finally:
        write_json(paths['package'] / 'reproduction.json', record)
    return 0


def execute(args):
    paths = layout(args.prefix)
    stages = stage_plan(args.live)
    if args.live and args.smoke:
        raise ValueError('--smoke cannot qualify a live run')
    if args.plan:
        print(json.dumps(dict(prefix=args.prefix, stages=stages, seed=SEED,
                              paths={k: str(v.relative_to(ROOT)) for k, v in paths.items()},
                              live=args.live, smoke=args.smoke), indent=2))
        return 0
    environment_state = configure_environment()
    try:
        return _execute_configured(args, paths, stages)
    finally:
        restore_environment(environment_state)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prefix', default='repro_' + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f'))
    parser.add_argument('--plan', action='store_true', help='Print isolated paths/stages without running them')
    parser.add_argument('--smoke', action='store_true', help='Full data/index rebuild; two queries/set, 14 mock runs')
    parser.add_argument('--live', action='store_true', help='Human-only future night session: vLLM preflight then full suite')
    parser.add_argument('--live-max-calls', type=int, default=50000)
    parser.add_argument('--dirty-owner-override',
                        help='Explicit owner label required when src/ or scripts/ differs from HEAD')
    args = parser.parse_args(argv)
    if args.live_max_calls <= 0:
        parser.error('--live-max-calls must be positive')
    return execute(args)


if __name__ == '__main__':
    raise SystemExit(main())
