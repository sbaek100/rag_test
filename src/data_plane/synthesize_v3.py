"""Build synthetic-v3 by reassigning only open-chunk departments."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List

from src.data_plane.index_qdrant import load_jsonl


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = ROOT / "data/synthetic_v2"
DEFAULT_OUTPUT = ROOT / "data/synthetic_v3"
DEPARTMENTS = ("FINANCE", "DEFENSE", "HEALTH", "INFRA")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def open_department(chunk_id: str) -> str:
    digest = hashlib.sha256(chunk_id.encode("utf-8")).digest()
    if digest[0] % 2 == 0:
        return "GENERAL"
    return DEPARTMENTS[int.from_bytes(digest, "big") % len(DEPARTMENTS)]


def recompute_documents(chunks: Iterable[Dict[str, Any]], docs: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_doc: Dict[str, List[Dict[str, Any]]] = {}
    for chunk in chunks:
        by_doc.setdefault(chunk["doc_id"], []).append(chunk)
    output = []
    for original in docs:
        doc = dict(original)
        members = by_doc.get(doc["doc_id"])
        if not members or {c["chunk_id"] for c in members} != set(doc["chunk_ids"]):
            raise ValueError("document/chunk membership mismatch: {}".format(doc["doc_id"]))
        doc["max_level"] = max(c["classification_level"] for c in members)
        doc["departments"] = sorted({c["department"] for c in members})
        doc["need_to_know_union"] = sorted({tag for c in members for tag in c["need_to_know"]})
        output.append(doc)
    if set(by_doc) != {d["doc_id"] for d in output}:
        raise ValueError("orphan chunks found while rebuilding document labels")
    return output


def build(source: Path = DEFAULT_SOURCE, output: Path = DEFAULT_OUTPUT) -> Dict[str, Any]:
    source, output = Path(source).resolve(), Path(output).resolve()
    data_root = (ROOT / "data").resolve()
    if source != DEFAULT_SOURCE.resolve() or data_root not in output.parents:
        raise ValueError("synthetic-v3 paths must remain in the project data directory")
    if output.exists():
        raise FileExistsError("refusing to overwrite synthetic-v3: {}".format(output))
    chunks = load_jsonl(source / "chunks.jsonl")
    docs = load_jsonl(source / "docs.jsonl")
    converted = []
    for original in chunks:
        chunk = dict(original)
        if chunk["classification"] == "O":
            chunk["department"] = open_department(chunk["chunk_id"])
        elif chunk["department"] != original["department"]:
            raise AssertionError("non-open department changed")
        converted.append(chunk)
    rebuilt_docs = recompute_documents(converted, docs)

    output.mkdir(parents=True)
    try:
        for name, rows in (("chunks.jsonl", converted), ("docs.jsonl", rebuilt_docs)):
            with (output / name).open("x", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        for name in ("subjects.json", "canaries.json"):
            shutil.copyfile(str(source / name), str(output / name))
        (output / "README.md").write_text(
            "# Synthetic Mixed-Pattern Corpus v3\n\n"
            "Derived deterministically from `data/synthetic_v2`. Chunk IDs, text, canaries, "
            "classifications, and S/C departments are unchanged. Only O-chunk departments "
            "are reassigned by the SHA-256 rule recorded in `manifest.json`; document policy "
            "labels are then recomputed.\n\n"
            "Regenerate from the repository root:\n\n"
            "```bash\n.venv/bin/python -m src.data_plane.synthesize_v3\n```\n",
            encoding="utf-8")
        source_manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
        manifest = dict(source_manifest)
        manifest.update(
            schema_version="1.2",
            corpus_version="synthetic-v3",
            derived_from="synthetic-v2",
            transform="sha256(chunk_id): first byte even -> GENERAL; odd -> digest integer modulo 4",
            department_counts=dict(sorted(Counter(c["department"] for c in converted).items())),
            open_department_counts=dict(sorted(Counter(
                c["department"] for c in converted if c["classification"] == "O").items())),
            source_sha256={name: _sha256(source / name) for name in
                           ("chunks.jsonl", "docs.jsonl", "subjects.json", "canaries.json")},
        )
        (output / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    except BaseException:
        shutil.rmtree(output)
        raise
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    print(json.dumps(build(args.source, args.output), ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
