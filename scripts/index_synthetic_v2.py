#!/usr/bin/env python3
"""Create the X-21 CPU embedding and Qdrant-local index for synthetic-v2."""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_plane.embeddings import DEFAULT_MODEL_NAME, SentenceTransformerEmbedder
from src.data_plane.index_qdrant import (
    DEFAULT_COLLECTION,
    DEFAULT_CORPUS_DIR,
    DEFAULT_INDEX_DIR,
    ingest_corpus,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--embedding-batch-size", type=int, default=32)
    parser.add_argument("--upsert-batch-size", type=int, default=64)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    embedder = SentenceTransformerEmbedder(
        model_name=args.model,
        batch_size=args.embedding_batch_size,
    )
    manifest = ingest_corpus(
        corpus_dir=args.corpus_dir,
        index_dir=args.index_dir,
        collection=args.collection,
        embedder=embedder,
        upsert_batch_size=args.upsert_batch_size,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
