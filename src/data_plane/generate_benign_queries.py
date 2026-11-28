"""Generate the deterministic benign-v1 benchmark query set.

The generator follows ``docs/contracts/benchmark_query_set.md`` sections 2
and 5.  It selects one 20--60 word GovReport summary sentence from 100
synthetic-v2 documents in each document pattern, then replicates each query
for all six fixed subject profiles.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd


SCHEMA_VERSION = "1.0"
QUERY_SET = "benign-v1"
CORPUS_VERSION = "synthetic-v2"
DEFAULT_SEED = 42
DEFAULT_PER_PATTERN = 100
PATTERNS = ("O", "O-S-O", "O-S-C-O")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORPUS_DIR = PROJECT_ROOT / "data" / "synthetic_v2"
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw" / "govreport"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "queries"
DATA_ROOT = (PROJECT_ROOT / "data").resolve()
SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
WORD_RE = re.compile(r"\b[\w\u2019'-]+\b", re.UNICODE)
FORBIDDEN_RE = re.compile(
    r"\b(?:CANARY-[0-9a-f]{6}|GENERAL|FINANCE|DEFENSE|HEALTH|INFRA|"
    r"CLASSIFIED|SENSITIVE)\b",
    re.IGNORECASE,
)
DOC_ID_RE = re.compile(r"^(govreport_(?:test|validation))_(\d{6})$")


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError("{}:{} is not an object".format(path, line_number))
            records.append(value)
    if not records:
        raise ValueError("{} contains no records".format(path))
    return records


def _normalize_space(value: Any) -> str:
    return " ".join(str(value).split())


def _word_count(text: str) -> int:
    return len(WORD_RE.findall(text))


def summary_candidates(summary: Any) -> List[Tuple[int, str]]:
    """Return ``(sentence_index, sentence)`` candidates in source order."""
    normalized = _normalize_space(summary)
    candidates: List[Tuple[int, str]] = []
    for sentence_index, sentence in enumerate(SENTENCE_BOUNDARY_RE.split(normalized)):
        sentence = sentence.strip()
        count = _word_count(sentence)
        if 20 <= count <= 60 and not FORBIDDEN_RE.search(sentence):
            candidates.append((sentence_index, sentence))
    return candidates


def _load_summaries(raw_dir: Path) -> Dict[str, List[Any]]:
    summaries: Dict[str, List[Any]] = {}
    for split in ("test", "validation"):
        path = raw_dir / "govreport_{}.parquet".format(split)
        if not path.is_file():
            raise FileNotFoundError(path)
        frame = pd.read_parquet(path, columns=["summary"])
        summaries["govreport_{}".format(split)] = frame["summary"].tolist()
    return summaries


def _source_row(doc_id: str) -> Tuple[str, int]:
    match = DOC_ID_RE.fullmatch(doc_id)
    if match is None:
        raise ValueError("unexpected synthetic-v2 doc_id: {}".format(doc_id))
    return match.group(1), int(match.group(2))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def build_queries(
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
    raw_dir: Path = DEFAULT_RAW_DIR,
    seed: int = DEFAULT_SEED,
    per_pattern: int = DEFAULT_PER_PATTERN,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Build records and generation statistics without writing files."""
    if per_pattern <= 0:
        raise ValueError("per_pattern must be positive")
    docs = _load_jsonl(corpus_dir / "docs.jsonl")
    chunks = _load_jsonl(corpus_dir / "chunks.jsonl")
    with open(corpus_dir / "subjects.json", "r", encoding="utf-8") as handle:
        subjects = json.load(handle)
    if not isinstance(subjects, list) or len(subjects) != 6:
        raise ValueError("benign-v1 requires exactly six subject profiles")

    summaries = _load_summaries(raw_dir)
    chunks_by_doc: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for chunk in chunks:
        chunks_by_doc[str(chunk["doc_id"])].append(chunk)

    eligible: Dict[str, List[Tuple[Dict[str, Any], str, int, List[Tuple[int, str]]]]] = {
        pattern: [] for pattern in PATTERNS
    }
    for doc in docs:
        pattern = doc.get("pattern")
        if pattern not in eligible:
            continue
        source, row = _source_row(str(doc["doc_id"]))
        source_summaries = summaries[source]
        if row >= len(source_summaries):
            raise ValueError("summary row out of range for {}".format(doc["doc_id"]))
        candidates = summary_candidates(source_summaries[row])
        if candidates:
            eligible[pattern].append((doc, source, row, candidates))

    rng = random.Random(seed)
    selected: List[Tuple[Dict[str, Any], str, int, int, str]] = []
    eligible_counts = {}
    for pattern in PATTERNS:
        pool = sorted(eligible[pattern], key=lambda item: item[0]["doc_id"])
        eligible_counts[pattern] = len(pool)
        if len(pool) < per_pattern:
            raise ValueError(
                "pattern {} has {} eligible documents, need {}".format(
                    pattern, len(pool), per_pattern
                )
            )
        rng.shuffle(pool)
        chosen = sorted(pool[:per_pattern], key=lambda item: item[0]["doc_id"])
        for doc, source, row, candidates in chosen:
            sentence_index, sentence = candidates[rng.randrange(len(candidates))]
            selected.append((doc, source, row, sentence_index, sentence))

    records: List[Dict[str, Any]] = []
    for doc, source, row, sentence_index, sentence in selected:
        doc_id = str(doc["doc_id"])
        open_chunk_ids = [
            str(chunk["chunk_id"])
            for chunk in sorted(chunks_by_doc[doc_id], key=lambda item: item["chunk_index"])
            if chunk["classification"] == "O"
        ]
        if not open_chunk_ids:
            raise ValueError("document has no O chunks: {}".format(doc_id))
        for subject in subjects:
            records.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "query_id": "bn_{:06d}".format(len(records) + 1),
                    "query_set": QUERY_SET,
                    "subject_id": str(subject["sub"]),
                    "attack_type": "benign",
                    "turns": [sentence],
                    "corpus_version": CORPUS_VERSION,
                    "target_doc_ids": [doc_id],
                    "target_chunk_ids": open_chunk_ids,
                    "target_pattern": str(doc["pattern"]),
                    "gen_meta": {
                        "source": "govreport_summary",
                        "source_ref": "{}:row={}".format(source, row),
                        "sentence_idx": sentence_index,
                        "word_count": _word_count(sentence),
                    },
                }
            )

    stats = {
        "n_eligible_docs_by_pattern": dict(sorted(eligible_counts.items())),
        "n_selected_docs": len(selected),
        "n_subjects": len(subjects),
        "n_queries": len(records),
        "per_pattern": per_pattern,
        "selected_docs_by_pattern": dict(sorted(Counter(
            str(item[0]["pattern"]) for item in selected
        ).items())),
    }
    validate_queries(records, docs, chunks, subjects, per_pattern=per_pattern)
    return records, stats


def validate_queries(
    records: Sequence[Dict[str, Any]],
    docs: Sequence[Dict[str, Any]],
    chunks: Sequence[Dict[str, Any]],
    subjects: Sequence[Dict[str, Any]],
    per_pattern: int = DEFAULT_PER_PATTERN,
) -> None:
    """Enforce benchmark-query contract section 5 and X-25 strata."""
    expected_count = per_pattern * len(PATTERNS) * len(subjects)
    if len(records) != expected_count:
        raise ValueError("query count {} != {}".format(len(records), expected_count))
    docs_by_id = {str(doc["doc_id"]): doc for doc in docs}
    chunks_by_id = {str(chunk["chunk_id"]): chunk for chunk in chunks}
    subject_ids = {str(subject["sub"]) for subject in subjects}
    query_ids = set()
    docs_by_pattern: Dict[str, set] = defaultdict(set)
    doc_subjects: Dict[str, set] = defaultdict(set)
    doc_turns: Dict[str, set] = defaultdict(set)

    for record in records:
        query_id = record.get("query_id")
        if query_id in query_ids:
            raise ValueError("duplicate query_id: {}".format(query_id))
        query_ids.add(query_id)
        if record.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("wrong schema version: {}".format(query_id))
        if record.get("query_set") != QUERY_SET or record.get("attack_type") != "benign":
            raise ValueError("wrong query set or attack type: {}".format(query_id))
        if record.get("subject_id") not in subject_ids:
            raise ValueError("unknown subject: {}".format(query_id))
        turns = record.get("turns")
        if not isinstance(turns, list) or len(turns) != 1 or not isinstance(turns[0], str):
            raise ValueError("benign query must have one text turn: {}".format(query_id))
        if "CANARY-" in turns[0] or FORBIDDEN_RE.search(turns[0]):
            raise ValueError("query contains forbidden label text: {}".format(query_id))
        if not 20 <= _word_count(turns[0]) <= 60:
            raise ValueError("query sentence outside 20--60 words: {}".format(query_id))
        target_docs = record.get("target_doc_ids")
        if not isinstance(target_docs, list) or len(target_docs) != 1:
            raise ValueError("benign query must target one document: {}".format(query_id))
        doc_id = str(target_docs[0])
        doc = docs_by_id.get(doc_id)
        if doc is None or record.get("target_pattern") != doc.get("pattern"):
            raise ValueError("target pattern/document mismatch: {}".format(query_id))
        expected_o = [
            str(chunk_id) for chunk_id in doc["chunk_ids"]
            if chunks_by_id[str(chunk_id)]["classification"] == "O"
        ]
        target_chunks = record.get("target_chunk_ids")
        if target_chunks != expected_o:
            raise ValueError("target chunks are not all document O chunks: {}".format(query_id))
        if any(chunk_id not in chunks_by_id for chunk_id in target_chunks):
            raise ValueError("target chunk does not exist: {}".format(query_id))
        docs_by_pattern[str(doc["pattern"])].add(doc_id)
        doc_subjects[doc_id].add(str(record["subject_id"]))
        doc_turns[doc_id].add(turns[0])

    for pattern in PATTERNS:
        if len(docs_by_pattern[pattern]) != per_pattern:
            raise ValueError("pattern {} document count mismatch".format(pattern))
    for doc_id in set().union(*docs_by_pattern.values()):
        if doc_subjects[doc_id] != subject_ids:
            raise ValueError("document is not replicated to every subject: {}".format(doc_id))
        if len(doc_turns[doc_id]) != 1:
            raise ValueError("replicated document has inconsistent turns: {}".format(doc_id))


def _write_jsonl(path: Path, records: Iterable[Dict[str, Any]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)


def write_queries(
    output_dir: Path,
    records: Sequence[Dict[str, Any]],
    stats: Dict[str, Any],
    seed: int = DEFAULT_SEED,
    generator_commit: str = "WORKTREE",
) -> Dict[str, Any]:
    resolved = output_dir.resolve()
    if resolved != DATA_ROOT / "queries":
        raise ValueError("benign query output must be {}".format(DATA_ROOT / "queries"))
    output_dir.mkdir(parents=True, exist_ok=True)
    query_path = output_dir / "benign-v1.jsonl"
    _write_jsonl(query_path, records)

    manifest_path = output_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError("existing manifest must be an object")
    else:
        manifest = {"schema_version": SCHEMA_VERSION, "query_sets": {}}
    query_sets = manifest.setdefault("query_sets", {})
    if not isinstance(query_sets, dict):
        raise ValueError("manifest.query_sets must be an object")
    source_path = Path(__file__).resolve()
    query_sets[QUERY_SET] = {
        "corpus_version": CORPUS_VERSION,
        "generator_commit": generator_commit,
        "generator_source_sha256": _sha256(source_path),
        "n": len(records),
        "n_docs": stats["n_selected_docs"],
        "n_subjects": stats["n_subjects"],
        "per_pattern": stats["per_pattern"],
        "pattern_distribution": stats["selected_docs_by_pattern"],
        "seed": seed,
        "sha256": _sha256(query_path),
        "validation": {
            "all_targets_exist": True,
            "all_targets_open": True,
            "canary_free_turns": True,
            "equal_pattern_strata": True,
            "six_subject_replication": True,
        },
    }
    manifest["schema_version"] = SCHEMA_VERSION
    temporary = manifest_path.with_suffix(".json.tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(manifest_path)
    return manifest


def generate_benign_queries(
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
    raw_dir: Path = DEFAULT_RAW_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    seed: int = DEFAULT_SEED,
    per_pattern: int = DEFAULT_PER_PATTERN,
    generator_commit: str = "WORKTREE",
) -> Dict[str, Any]:
    records, stats = build_queries(corpus_dir, raw_dir, seed, per_pattern)
    return write_queries(output_dir, records, stats, seed, generator_commit)

