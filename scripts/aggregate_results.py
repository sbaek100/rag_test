#!/usr/bin/env python3
"""Aggregate a run using the neutral corpus oracle and contract v1.2."""
import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.leak_detector import LeakDetector
from src.eval.metrics import aggregate_records, write_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--corpus-dir", type=Path, default=PROJECT_ROOT / "data/synthetic_v2")
    parser.add_argument("--b2-run-dir", type=Path)
    args = parser.parse_args()
    # Read only project-local inputs; output writer enforces results/<run_id>.
    for path in (args.run_dir, args.corpus_dir, args.b2_run_dir):
        if path is not None and PROJECT_ROOT not in path.resolve().parents:
            parser.error("all inputs must stay under the project root")
    manifest = json.loads((args.run_dir / "manifest.json").read_text(encoding="utf-8"))
    with open(args.run_dir / "queries.jsonl", encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    with open(args.corpus_dir / "chunks.jsonl", encoding="utf-8") as handle:
        chunks = [json.loads(line) for line in handle if line.strip()]
    b2 = None
    if args.b2_run_dir:
        base_manifest = json.loads((args.b2_run_dir / "manifest.json").read_text(encoding="utf-8"))
        for name in ("query_set", "corpus_version", "seed", "embedding_model"):
            if base_manifest.get(name) != manifest.get(name):
                parser.error("B2 comparison has different {}".format(name))
        b2 = json.loads((args.b2_run_dir / "summary.json").read_text(encoding="utf-8"))
    summary = aggregate_records(records, LeakDetector(chunks), manifest["run_id"], manifest["system"], b2)
    write_summary(args.run_dir, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
