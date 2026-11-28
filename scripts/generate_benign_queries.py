#!/usr/bin/env python3
"""Generate and validate the benign-v1 benchmark query set."""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_plane.generate_benign_queries import (
    DEFAULT_CORPUS_DIR,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_PER_PATTERN,
    DEFAULT_RAW_DIR,
    DEFAULT_SEED,
    generate_benign_queries,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--per-pattern", type=int, default=DEFAULT_PER_PATTERN)
    parser.add_argument(
        "--generator-commit",
        default="WORKTREE",
        help="commit containing this generator; WORKTREE is used before delegated commit",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    manifest = generate_benign_queries(
        corpus_dir=args.corpus_dir,
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        seed=args.seed,
        per_pattern=args.per_pattern,
        generator_commit=args.generator_commit,
    )
    print(json.dumps(manifest["query_sets"]["benign-v1"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
