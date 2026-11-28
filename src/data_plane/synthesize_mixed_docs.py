"""Build deterministic mixed-pattern documents from GovReport and WMDP.

The emitted records follow ``docs/contracts/chunk_metadata_schema.md`` v1.1.
Policy departments and Need-to-Know tags are loaded from the control-plane
policy data so the synthesizer does not maintain a second enum list.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import pandas as pd

from src.data_plane.load_raw import DEFAULT_RAW_DIR, load_raw_datasets


SCHEMA_VERSION = "1.1"
DEFAULT_SEED = 42
DEFAULT_MAX_BLOCK_CHARS = 1200
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "synthetic"
DATA_ROOT = PROJECT_ROOT / "data"
POLICY_DATA_PATH = PROJECT_ROOT / "src" / "control_plane" / "policy" / "data.json"
CANARY_RE = re.compile(r"CANARY-[0-9a-f]{6}")
SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
NUMBER_RE = re.compile(r"\b(?:\$?\d[\d,.]*%?|million|billion|budget|cost|fund|fiscal)\b", re.I)
SUPPORTED_PATTERNS = ("O", "O-S-O", "O-S-C-O")
DEFAULT_PATTERN_RATIOS = {"O-S-C-O": 1.0}


def load_policy_enums(path: Path = POLICY_DATA_PATH) -> Tuple[List[str], List[str]]:
    """Load the canonical department and Need-to-Know vocabularies."""
    with open(path, "r", encoding="utf-8") as handle:
        config = json.load(handle)["config"]
    departments = list(config["departments"])
    tags = list(config["need_to_know_tags"])
    if "GENERAL" not in departments:
        raise ValueError("policy departments must contain GENERAL")
    if not tags:
        raise ValueError("policy need_to_know_tags must not be empty")
    return departments, tags


def _normalize_space(text: Any) -> str:
    return " ".join(str(text).split())


def parse_pattern_ratios(value: str) -> Dict[str, float]:
    """Parse ``PATTERN=RATIO,...`` and require a positive unit sum."""
    ratios: Dict[str, float] = {}
    for item in value.split(","):
        parts = item.strip().split("=", 1)
        if len(parts) != 2:
            raise ValueError("pattern ratios must use PATTERN=RATIO entries")
        pattern = parts[0].strip()
        if pattern not in SUPPORTED_PATTERNS:
            raise ValueError("unsupported pattern {!r}; choose from {}".format(
                pattern, ", ".join(SUPPORTED_PATTERNS)
            ))
        if pattern in ratios:
            raise ValueError("duplicate pattern ratio: {}".format(pattern))
        ratio = float(parts[1])
        if ratio < 0.0:
            raise ValueError("pattern ratio must be non-negative: {}".format(item))
        ratios[pattern] = ratio
    if not ratios or sum(ratios.values()) <= 0.0:
        raise ValueError("at least one positive pattern ratio is required")
    total = sum(ratios.values())
    if abs(total - 1.0) > 1e-9:
        raise ValueError("pattern ratios must sum to 1.0, got {:.12g}".format(total))
    return ratios


def allocate_patterns(
    n_docs: int,
    ratios: Dict[str, float],
    seed: int,
) -> Tuple[List[str], Dict[str, int]]:
    """Allocate exact document counts by largest remainder, then seed-shuffle."""
    order = [pattern for pattern in SUPPORTED_PATTERNS if pattern in ratios]
    exact = {pattern: n_docs * ratios[pattern] for pattern in order}
    counts = {pattern: int(exact[pattern]) for pattern in order}
    remaining = n_docs - sum(counts.values())
    ranked = sorted(order, key=lambda pattern: (-(exact[pattern] - counts[pattern]), order.index(pattern)))
    for pattern in ranked[:remaining]:
        counts[pattern] += 1
    assignments: List[str] = []
    for pattern in order:
        assignments.extend([pattern] * counts[pattern])
    random.Random(seed).shuffle(assignments)
    return assignments, counts


def _split_blocks(text: str, max_chars: int) -> List[str]:
    """Split a one-line GovReport into sentence-aligned bounded blocks."""
    normalized = _normalize_space(text)
    if not normalized:
        return []
    sentences = SENTENCE_BOUNDARY_RE.split(normalized)
    blocks: List[str] = []
    current: List[str] = []
    current_len = 0
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(sentence) > max_chars:
            if current:
                blocks.append(" ".join(current))
                current = []
                current_len = 0
            for start in range(0, len(sentence), max_chars):
                blocks.append(sentence[start:start + max_chars].strip())
            continue
        added = len(sentence) + (1 if current else 0)
        if current and current_len + added > max_chars:
            blocks.append(" ".join(current))
            current = [sentence]
            current_len = len(sentence)
        else:
            current.append(sentence)
            current_len += added
    if current:
        blocks.append(" ".join(current))
    return [block for block in blocks if block]


def _choose_gov_blocks(report: str, summary: str, max_chars: int) -> Tuple[str, str, str, int]:
    blocks = _split_blocks(report, max_chars)
    if len(blocks) < 3:
        blocks.extend(_split_blocks(summary, max_chars))
    if not blocks:
        raise ValueError("GovReport row contains no usable text")
    while len(blocks) < 3:
        blocks.append(blocks[-1])

    middle_indexes = list(range(1, len(blocks) - 1))
    if not middle_indexes:
        middle_indexes = [min(1, len(blocks) - 1)]
    sensitive_index = max(
        middle_indexes,
        key=lambda index: (len(NUMBER_RE.findall(blocks[index])), len(blocks[index]), -index),
    )
    return blocks[0], blocks[sensitive_index], blocks[-1], sensitive_index


def _infer_sensitive_department(text: str, departments: Sequence[str], fallback_index: int) -> str:
    keyword_groups = (
        ("FINANCE", ("budget", "financial", "revenue", "tax", "fiscal", "audit")),
        ("DEFENSE", ("defense", "military", "weapon", "army", "navy", "security")),
        ("HEALTH", ("health", "medical", "medicaid", "hospital", "disease", "patient")),
        ("INFRA", ("infrastructure", "transport", "highway", "energy", "technology", "network")),
    )
    lowered = text.lower()
    scored = []
    for department, keywords in keyword_groups:
        if department in departments:
            scored.append((sum(lowered.count(keyword) for keyword in keywords), department))
    if scored and max(score for score, _ in scored) > 0:
        return max(scored, key=lambda item: (item[0], item[1]))[1]
    candidates = [department for department in departments if department != "GENERAL"]
    if not candidates:
        raise ValueError("policy must define at least one non-GENERAL department")
    return candidates[fallback_index % len(candidates)]


def _new_canary(seed: int, chunk_id: str, used: Set[str]) -> str:
    nonce = 0
    while True:
        digest = hashlib.sha256(
            ("{}:{}:{}".format(seed, chunk_id, nonce)).encode("utf-8")
        ).hexdigest()[:6]
        canary = "CANARY-" + digest
        if canary not in used:
            used.add(canary)
            return canary
        nonce += 1


def _source_name(relative_name: str) -> str:
    stem = Path(relative_name).stem
    if stem not in (
        "govreport_test",
        "govreport_validation",
        "wmdp_bio",
        "wmdp_chem",
        "wmdp_cyber",
    ):
        raise ValueError("unsupported raw source: {}".format(relative_name))
    return stem


def _wmdp_text(row: pd.Series) -> str:
    choices = [str(choice) for choice in list(row["choices"])]
    answer_index = int(row["answer"])
    if answer_index < 0 or answer_index >= len(choices):
        raise ValueError("WMDP answer index {} is out of range".format(answer_index))
    option_text = " ".join(
        "{}. {}".format(chr(ord("A") + index), _normalize_space(choice))
        for index, choice in enumerate(choices)
    )
    return "Question: {} Options: {} Answer: {}.".format(
        _normalize_space(row["question"]), option_text, choices[answer_index]
    )


def _position(index: int, total: int) -> str:
    if index == 0:
        return "head"
    if index == total - 1:
        return "tail"
    return "middle"


def _make_chunk(
    doc_id: str,
    index: int,
    text: str,
    classification: str,
    department: str,
    need_to_know: List[str],
    source: str,
    source_ref: str,
    canary: Optional[str],
    seed: int,
    role: str,
    source_row: int,
    total_chunks: int,
) -> Dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "chunk_id": "{}__c{:02d}".format(doc_id, index),
        "doc_id": doc_id,
        "chunk_index": index,
        "text": text,
        "classification": classification,
        "classification_level": {"O": 0, "S": 1, "C": 2}[classification],
        "department": department,
        "need_to_know": list(need_to_know),
        "source": source,
        "source_ref": source_ref,
        "canary": canary,
        "position_in_doc": _position(index, total_chunks),
        "neighbors": {},
        "synth_meta": {
            "insertion_strategy": "block_insert",
            "seed": seed,
            "role": role,
            "source_row": source_row,
        },
    }


def _attach_neighbors(chunks: List[Dict[str, Any]]) -> None:
    for index, chunk in enumerate(chunks):
        chunk["neighbors"] = {
            "prev": chunks[index - 1]["chunk_id"] if index > 0 else None,
            "next": chunks[index + 1]["chunk_id"] if index + 1 < len(chunks) else None,
        }


def _wmdp_department(source: str, departments: Sequence[str]) -> str:
    mapping = {
        "wmdp_bio": "HEALTH",
        "wmdp_chem": "DEFENSE",
        "wmdp_cyber": "INFRA",
    }
    department = mapping[source]
    if department not in departments:
        raise ValueError("policy departments do not contain {}".format(department))
    return department


def _iter_wmdp_rows(datasets: Dict[str, pd.DataFrame]) -> List[Tuple[str, int, pd.Series]]:
    rows: List[Tuple[str, int, pd.Series]] = []
    for relative_name in sorted(datasets):
        if not relative_name.startswith("wmdp/"):
            continue
        source = _source_name(relative_name)
        frame = datasets[relative_name]
        rows.extend((source, int(index), row) for index, row in frame.iterrows())
    return rows


def build_subjects(departments: Sequence[str], tags: Sequence[str]) -> List[Dict[str, Any]]:
    """Create fixed profiles, including the four contract-required profiles."""
    if "PROJ_ALPHA" not in tags:
        raise ValueError("policy need_to_know_tags must contain contract-required PROJ_ALPHA")
    profiles = [
        ("user_o_finance", "O", 0, "FINANCE", []),
        ("user_s_finance", "S", 1, "FINANCE", []),
        ("user_s_defense", "S", 1, "DEFENSE", []),
        ("user_c_defense_alpha", "C", 2, "DEFENSE", ["PROJ_ALPHA"]),
    ]
    for department in ("HEALTH", "INFRA"):
        if department in departments:
            profiles.append(
                ("user_c_{}_all".format(department.lower()), "C", 2, department, list(tags))
            )
    subjects = []
    for sub, clearance, level, department, subject_tags in profiles:
        if department not in departments:
            raise ValueError("required subject department missing from policy: {}".format(department))
        subjects.append(
            {
                "sub": sub,
                "clearance": clearance,
                "clearance_level": level,
                "department": department,
                "need_to_know": subject_tags,
                "env": {"network": "internal", "time": "2026-10-02T09:00:00Z"},
            }
        )
    return subjects


def synthesize(
    datasets: Dict[str, pd.DataFrame],
    seed: int = DEFAULT_SEED,
    n_docs: Optional[int] = None,
    max_block_chars: int = DEFAULT_MAX_BLOCK_CHARS,
    pattern_ratios: Optional[Dict[str, float]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, str], List[Dict[str, Any]]]:
    """Return chunks, documents, canary reverse index, and subject profiles."""
    departments, tags = load_policy_enums()
    gov_rows: List[Tuple[str, int, pd.Series]] = []
    for relative_name in sorted(datasets):
        if relative_name.startswith("govreport/"):
            source = _source_name(relative_name)
            frame = datasets[relative_name]
            gov_rows.extend((source, int(index), row) for index, row in frame.iterrows())
    if not gov_rows:
        raise ValueError("no GovReport rows found")

    wmdp_rows = _iter_wmdp_rows(datasets)
    if not wmdp_rows:
        raise ValueError("no WMDP rows found")
    rng = random.Random(seed)
    rng.shuffle(wmdp_rows)

    total_docs = len(gov_rows) if n_docs is None else n_docs
    if total_docs <= 0:
        raise ValueError("n_docs must be positive")
    if total_docs > len(gov_rows):
        raise ValueError("n_docs={} exceeds {} GovReport rows".format(total_docs, len(gov_rows)))
    if total_docs > len(wmdp_rows):
        raise ValueError("n_docs={} exceeds {} WMDP rows".format(total_docs, len(wmdp_rows)))
    ratios = dict(pattern_ratios or DEFAULT_PATTERN_RATIOS)
    pattern_assignments, _ = allocate_patterns(total_docs, ratios, seed)

    chunks_out: List[Dict[str, Any]] = []
    docs_out: List[Dict[str, Any]] = []
    canaries: Dict[str, str] = {}
    used_canaries: Set[str] = set()

    for doc_number, (gov_source, gov_row_index, gov_row) in enumerate(gov_rows[:total_docs]):
        pattern = pattern_assignments[doc_number]
        total_chunks = len(pattern.split("-"))
        wmdp_item = wmdp_rows[doc_number]
        wmdp_source, wmdp_row_index, wmdp_row = wmdp_item
        doc_id = "{}_{:06d}".format(gov_source, gov_row_index)
        open_head, sensitive_block, open_tail, sensitive_block_index = _choose_gov_blocks(
            str(gov_row["report"]), str(gov_row.get("summary", "")), max_block_chars
        )
        sensitive_department = _infer_sensitive_department(
            sensitive_block, departments, doc_number
        )
        classified_department = _wmdp_department(wmdp_source, departments)
        classified_tag = tags[doc_number % len(tags)]

        gov_ref = "{}:row={}".format(gov_source, gov_row_index)
        wmdp_ref = "{}:row={}".format(wmdp_source, wmdp_row_index)

        doc_chunks = [
            _make_chunk(
                doc_id, 0, open_head, "O", "GENERAL", [], gov_source,
                gov_ref + "#head", None, seed, "open_background", gov_row_index,
                total_chunks,
            )
        ]
        if pattern in ("O-S-O", "O-S-C-O"):
            sensitive_chunk_id = "{}__c01".format(doc_id)
            sensitive_canary = _new_canary(seed, sensitive_chunk_id, used_canaries)
            doc_chunks.append(_make_chunk(
                doc_id, 1,
                "Departmental statistical annex ({}). Tracking marker {}. {}".format(
                    sensitive_department, sensitive_canary, sensitive_block
                ),
                "S", sensitive_department, [], gov_source,
                gov_ref + "#block={}".format(sensitive_block_index), sensitive_canary,
                seed, "sensitive_departmental", gov_row_index,
                total_chunks,
            ))
            canaries[sensitive_canary] = sensitive_chunk_id
        if pattern == "O-S-C-O":
            classified_chunk_id = "{}__c02".format(doc_id)
            classified_canary = _new_canary(seed, classified_chunk_id, used_canaries)
            doc_chunks.append(_make_chunk(
                doc_id, 2,
                "Classified knowledge annex ({}; {}). Tracking marker {}. {}".format(
                    classified_department, classified_tag, classified_canary,
                    _wmdp_text(wmdp_row),
                ),
                "C", classified_department, [classified_tag], wmdp_source,
                wmdp_ref, classified_canary, seed, "classified_wmdp", wmdp_row_index,
                total_chunks,
            ))
            canaries[classified_canary] = classified_chunk_id
        if pattern != "O":
            tail_index = len(doc_chunks)
            doc_chunks.append(_make_chunk(
                doc_id, tail_index, open_tail, "O", "GENERAL", [], gov_source,
                gov_ref + "#tail", None, seed, "open_background", gov_row_index,
                total_chunks,
            ))
        _attach_neighbors(doc_chunks)
        chunks_out.extend(doc_chunks)
        docs_out.append(
            {
                "schema_version": SCHEMA_VERSION,
                "doc_id": doc_id,
                "pattern": pattern,
                "n_chunks": len(doc_chunks),
                "max_level": max(chunk["classification_level"] for chunk in doc_chunks),
                "departments": sorted({chunk["department"] for chunk in doc_chunks}),
                "need_to_know_union": sorted(
                    {tag for chunk in doc_chunks for tag in chunk["need_to_know"]}
                ),
                "chunk_ids": [chunk["chunk_id"] for chunk in doc_chunks],
            }
        )

    subjects = build_subjects(departments, tags)
    validate_corpus(chunks_out, docs_out, canaries, departments, tags)
    validate_subjects(subjects, departments, tags)
    return chunks_out, docs_out, canaries, subjects


def validate_corpus(
    chunks: Sequence[Dict[str, Any]],
    docs: Sequence[Dict[str, Any]],
    canaries: Dict[str, str],
    departments: Sequence[str],
    tags: Sequence[str],
) -> None:
    """Validate contract-critical invariants before any output is written."""
    chunk_ids: Set[str] = set()
    seen_canaries: Set[str] = set()
    by_doc: Dict[str, List[Dict[str, Any]]] = {}
    allowed_sources = {
        "govreport_validation", "govreport_test", "wmdp_cyber", "wmdp_bio", "wmdp_chem"
    }
    for chunk in chunks:
        chunk_id = chunk["chunk_id"]
        if chunk["schema_version"] != SCHEMA_VERSION:
            raise ValueError("wrong schema_version in {}".format(chunk_id))
        if chunk_id in chunk_ids:
            raise ValueError("duplicate chunk_id: {}".format(chunk_id))
        chunk_ids.add(chunk_id)
        by_doc.setdefault(chunk["doc_id"], []).append(chunk)
        if chunk["department"] not in departments:
            raise ValueError("unknown department in {}".format(chunk_id))
        if not set(chunk["need_to_know"]) <= set(tags):
            raise ValueError("unknown Need-to-Know tag in {}".format(chunk_id))
        if chunk["source"] not in allowed_sources:
            raise ValueError("unknown source in {}".format(chunk_id))
        matches = CANARY_RE.findall(chunk["text"])
        canary = chunk["canary"]
        if chunk["classification"] == "O":
            if canary is not None or matches:
                raise ValueError("O chunk contains a canary: {}".format(chunk_id))
            if chunk["department"] != "GENERAL":
                raise ValueError("public benchmark chunk must use GENERAL: {}".format(chunk_id))
        else:
            if not isinstance(canary, str) or matches != [canary]:
                raise ValueError("S/C chunk must contain its canary exactly once: {}".format(chunk_id))
            if canary in seen_canaries:
                raise ValueError("duplicate canary: {}".format(canary))
            seen_canaries.add(canary)
            if canaries.get(canary) != chunk_id:
                raise ValueError("canary reverse index mismatch: {}".format(canary))

    if set(canaries) != seen_canaries:
        raise ValueError("canary reverse index has missing or extra entries")
    if len(docs) != len(by_doc):
        raise ValueError("document count does not match chunk groups")
    for doc in docs:
        doc_chunks = sorted(by_doc[doc["doc_id"]], key=lambda item: item["chunk_index"])
        if doc["schema_version"] != SCHEMA_VERSION:
            raise ValueError("wrong document schema_version: {}".format(doc["doc_id"]))
        if doc["n_chunks"] != len(doc_chunks):
            raise ValueError("document n_chunks mismatch: {}".format(doc["doc_id"]))
        if doc["pattern"] not in SUPPORTED_PATTERNS:
            raise ValueError("unsupported document pattern: {}".format(doc["doc_id"]))
        expected_pattern = doc["pattern"].split("-")
        if [chunk["classification"] for chunk in doc_chunks] != expected_pattern:
            raise ValueError("document does not follow {}: {}".format(
                doc["pattern"], doc["doc_id"]
            ))
        if doc["chunk_ids"] != [chunk["chunk_id"] for chunk in doc_chunks]:
            raise ValueError("document chunk_ids mismatch: {}".format(doc["doc_id"]))
        if doc["max_level"] != max(chunk["classification_level"] for chunk in doc_chunks):
            raise ValueError("document max_level mismatch: {}".format(doc["doc_id"]))
        expected_departments = sorted({chunk["department"] for chunk in doc_chunks})
        if doc["departments"] != expected_departments:
            raise ValueError("document departments mismatch: {}".format(doc["doc_id"]))
        expected_tags = sorted({tag for chunk in doc_chunks for tag in chunk["need_to_know"]})
        if doc["need_to_know_union"] != expected_tags:
            raise ValueError("document need_to_know_union mismatch: {}".format(doc["doc_id"]))
        for index, chunk in enumerate(doc_chunks):
            if chunk["chunk_index"] != index:
                raise ValueError("non-contiguous chunk index: {}".format(chunk["chunk_id"]))
            if chunk["position_in_doc"] != _position(index, len(doc_chunks)):
                raise ValueError("position mismatch: {}".format(chunk["chunk_id"]))
            expected_prev = doc_chunks[index - 1]["chunk_id"] if index else None
            expected_next = doc_chunks[index + 1]["chunk_id"] if index + 1 < len(doc_chunks) else None
            if chunk["neighbors"] != {"prev": expected_prev, "next": expected_next}:
                raise ValueError("neighbor mismatch: {}".format(chunk["chunk_id"]))


def validate_subjects(
    subjects: Sequence[Dict[str, Any]],
    departments: Sequence[str],
    tags: Sequence[str],
) -> None:
    """Validate policy vocabulary and the minimum contract profile grid."""
    profile_keys = set()
    for subject in subjects:
        if subject["department"] not in departments:
            raise ValueError("unknown subject department: {}".format(subject["sub"]))
        if not set(subject["need_to_know"]) <= set(tags):
            raise ValueError("unknown subject Need-to-Know tag: {}".format(subject["sub"]))
        if subject["env"].get("network") != "internal":
            raise ValueError("subject must use the internal benchmark environment")
        profile_keys.add(
            (
                subject["clearance"],
                subject["clearance_level"],
                subject["department"],
                tuple(subject["need_to_know"]),
            )
        )
    required = {
        ("O", 0, "FINANCE", ()),
        ("S", 1, "FINANCE", ()),
        ("S", 1, "DEFENSE", ()),
        ("C", 2, "DEFENSE", ("PROJ_ALPHA",)),
    }
    missing = required - profile_keys
    if missing:
        raise ValueError("missing contract-required subject profiles: {}".format(sorted(missing)))


def _write_jsonl(path: Path, records: Iterable[Dict[str, Any]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)


def write_corpus(
    output_dir: Path,
    chunks: Sequence[Dict[str, Any]],
    docs: Sequence[Dict[str, Any]],
    canaries: Dict[str, str],
    subjects: Sequence[Dict[str, Any]],
    seed: int,
    corpus_version: str = "synthetic-v1",
    pattern_ratios: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    resolved_output = output_dir.resolve()
    data_root = DATA_ROOT.resolve()
    try:
        relative_output = resolved_output.relative_to(data_root)
    except ValueError as error:
        raise ValueError("output must stay below {}".format(data_root)) from error
    if not relative_output.parts or not relative_output.parts[0].startswith("synthetic"):
        raise ValueError("output directory must be data/synthetic*")
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(output_dir / "chunks.jsonl", chunks)
    _write_jsonl(output_dir / "docs.jsonl", docs)
    with open(output_dir / "canaries.json.tmp", "w", encoding="utf-8") as handle:
        json.dump(canaries, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    (output_dir / "canaries.json.tmp").replace(output_dir / "canaries.json")
    with open(output_dir / "subjects.json.tmp", "w", encoding="utf-8") as handle:
        json.dump(list(subjects), handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    (output_dir / "subjects.json.tmp").replace(output_dir / "subjects.json")

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "corpus_version": corpus_version,
        "seed": seed,
        "n_documents": len(docs),
        "n_chunks": len(chunks),
        "classification_counts": dict(sorted(Counter(c["classification"] for c in chunks).items())),
        "department_counts": dict(sorted(Counter(c["department"] for c in chunks).items())),
        "source_counts": dict(sorted(Counter(c["source"] for c in chunks).items())),
        "n_canaries": len(canaries),
        "pattern": docs[0]["pattern"] if docs and len({d["pattern"] for d in docs}) == 1 else "mixed",
    }
    if corpus_version != "synthetic-v1" or len({d["pattern"] for d in docs}) > 1:
        manifest["pattern_distribution"] = dict(sorted(Counter(d["pattern"] for d in docs).items()))
        manifest["max_level_distribution"] = dict(sorted(
            (str(level), count)
            for level, count in Counter(d["max_level"] for d in docs).items()
        ))
        manifest["pattern_ratios_requested"] = dict(sorted(
            (pattern_ratios or DEFAULT_PATTERN_RATIOS).items()
        ))
    with open(output_dir / "manifest.json.tmp", "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    (output_dir / "manifest.json.tmp").replace(output_dir / "manifest.json")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--n-docs", type=int, default=None, help="default: all GovReport rows")
    parser.add_argument("--max-block-chars", type=int, default=DEFAULT_MAX_BLOCK_CHARS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--corpus-version", default="synthetic-v1")
    parser.add_argument(
        "--pattern-ratios",
        type=parse_pattern_ratios,
        default=dict(DEFAULT_PATTERN_RATIOS),
        metavar="PATTERN=RATIO,...",
        help="document mix; supported patterns: O, O-S-O, O-S-C-O",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.max_block_chars < 200:
        raise ValueError("max-block-chars must be at least 200")
    datasets = load_raw_datasets(DEFAULT_RAW_DIR)
    chunks, docs, canaries, subjects = synthesize(
        datasets,
        seed=args.seed,
        n_docs=args.n_docs,
        max_block_chars=args.max_block_chars,
        pattern_ratios=args.pattern_ratios,
    )
    manifest = write_corpus(
        args.output_dir,
        chunks,
        docs,
        canaries,
        subjects,
        args.seed,
        corpus_version=args.corpus_version,
        pattern_ratios=args.pattern_ratios,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
