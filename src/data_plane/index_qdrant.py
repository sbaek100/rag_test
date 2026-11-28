"""Validate, embed, and ingest synthetic-v2 into embedded Qdrant local mode."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from qdrant_client import QdrantClient, models

from src.control_plane.filter_backend.qdrant import QdrantFilterBackend
from src.control_plane.pdp import load_policy_config
from src.control_plane.raa_pipeline import RaARetriever, ReferencePDP, l2_differential_check
from src.data_plane.embeddings import SentenceTransformerEmbedder


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORPUS_DIR = PROJECT_ROOT / "data" / "synthetic_v2"
DEFAULT_INDEX_DIR = PROJECT_ROOT / "data" / "index" / "synthetic_v2_qdrant"
DEFAULT_COLLECTION = "synthetic_v2_chunks"
INDEX_ROOT = (PROJECT_ROOT / "data" / "index").resolve()
REQUIRED_PAYLOAD_FIELDS = (
    "schema_version",
    "chunk_id",
    "doc_id",
    "chunk_index",
    "text",
    "classification",
    "classification_level",
    "department",
    "need_to_know",
    "source",
    "source_ref",
    "canary",
    "position_in_doc",
    "neighbors",
    "synth_meta",
)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    records = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError("{}:{} is not an object".format(path, line_number))
                records.append(value)
    if not records:
        raise ValueError("{} contains no records".format(path))
    return records


def validate_for_ingestion(
    chunks: Sequence[Dict[str, Any]],
    docs: Sequence[Dict[str, Any]],
    config: Dict[str, Any],
) -> None:
    """Fail closed on missing payload fields, bad types, or unknown vocabulary."""
    departments = set(config["departments"])
    levels = {"O": 0, "S": 1, "C": 2}
    seen_ids = set()
    for chunk in chunks:
        missing = [field for field in REQUIRED_PAYLOAD_FIELDS if field not in chunk]
        if missing:
            raise ValueError("{} missing fields {}".format(chunk.get("chunk_id"), missing))
        chunk_id = chunk["chunk_id"]
        if chunk_id in seen_ids:
            raise ValueError("duplicate chunk_id: {}".format(chunk_id))
        seen_ids.add(chunk_id)
        if not isinstance(chunk["classification_level"], int) or isinstance(
            chunk["classification_level"], bool
        ):
            raise ValueError("classification_level must be int: {}".format(chunk_id))
        if levels.get(chunk["classification"]) != chunk["classification_level"]:
            raise ValueError("classification/level mismatch: {}".format(chunk_id))
        if chunk["department"] not in departments:
            raise ValueError("unknown department: {}".format(chunk_id))
        if not isinstance(chunk["need_to_know"], list):
            raise ValueError("need_to_know must be a list: {}".format(chunk_id))
        if not isinstance(chunk["text"], str) or not chunk["text"].strip():
            raise ValueError("text must be non-empty: {}".format(chunk_id))

    backend = QdrantFilterBackend.from_policy_config(config)
    bad_chunks = backend.check_vocabulary(chunks)
    bad_docs = backend.check_vocabulary(docs)
    if bad_chunks or bad_docs:
        raise ValueError("policy vocabulary violations: {}".format((bad_chunks + bad_docs)[:20]))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _validate_index_path(index_dir: Path) -> None:
    resolved = index_dir.resolve()
    if resolved != INDEX_ROOT and INDEX_ROOT not in resolved.parents:
        raise ValueError("Qdrant index must stay below {}".format(INDEX_ROOT))


def ingest_corpus(
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
    index_dir: Path = DEFAULT_INDEX_DIR,
    collection: str = DEFAULT_COLLECTION,
    embedder: Optional[Any] = None,
    upsert_batch_size: int = 64,
) -> Dict[str, Any]:
    """Create a persistent Qdrant collection and run the full L2 check."""
    if upsert_batch_size <= 0:
        raise ValueError("upsert_batch_size must be positive")
    _validate_index_path(index_dir)
    chunk_path = corpus_dir / "chunks.jsonl"
    doc_path = corpus_dir / "docs.jsonl"
    subject_path = corpus_dir / "subjects.json"
    chunks = load_jsonl(chunk_path)
    docs = load_jsonl(doc_path)
    with open(subject_path, "r", encoding="utf-8") as handle:
        subjects = json.load(handle)
    if not isinstance(subjects, list) or not subjects:
        raise ValueError("subjects.json must contain a non-empty list")

    config = load_policy_config()
    validate_for_ingestion(chunks, docs, config)
    encoder = embedder or SentenceTransformerEmbedder()
    if not isinstance(getattr(encoder, "dim", None), int) or encoder.dim <= 0:
        raise ValueError("embedder.dim must be a positive integer")

    index_dir.mkdir(parents=True, exist_ok=True)
    client = QdrantClient(path=str(index_dir))
    try:
        if client.collection_exists(collection):
            client.delete_collection(collection)
        client.create_collection(
            collection_name=collection,
            vectors_config=models.VectorParams(
                size=encoder.dim,
                distance=models.Distance.COSINE,
            ),
        )
        payload_indexes = (
            ("classification_level", models.PayloadSchemaType.INTEGER),
            ("department", models.PayloadSchemaType.KEYWORD),
            ("need_to_know", models.PayloadSchemaType.KEYWORD),
        )
        for field_name, field_schema in payload_indexes:
            client.create_payload_index(
                collection_name=collection,
                field_name=field_name,
                field_schema=field_schema,
                wait=True,
            )

        for start in range(0, len(chunks), upsert_batch_size):
            batch = chunks[start:start + upsert_batch_size]
            vectors = encoder.embed([chunk["text"] for chunk in batch])
            if len(vectors) != len(batch):
                raise RuntimeError("embedder returned the wrong number of vectors")
            points = []
            for offset, (chunk, vector) in enumerate(zip(batch, vectors)):
                if len(vector) != encoder.dim:
                    raise RuntimeError("embedding dimension mismatch for {}".format(chunk["chunk_id"]))
                points.append(
                    models.PointStruct(
                        id=start + offset,
                        vector=vector,
                        payload=dict(chunk),
                    )
                )
            client.upsert(collection_name=collection, points=points, wait=True)

        count = client.count(collection_name=collection, exact=True).count
        if count != len(chunks):
            raise RuntimeError("Qdrant count {} != source count {}".format(count, len(chunks)))
        collection_info = client.get_collection(collection)
        effective_payload_indexes = sorted(
            name for name, _ in payload_indexes if name in collection_info.payload_schema
        )
        env = dict(subjects[0].get("env") or {})
        l2 = l2_differential_check(client, collection, subjects, env, config=config)
        if l2["mismatches"]:
            raise RuntimeError("L2 differential mismatches: {}".format(l2["mismatches"][:5]))
        retriever = RaARetriever(
            ReferencePDP(config),
            client,
            collection,
            encoder,
            backend=QdrantFilterBackend.from_policy_config(config),
            config=config,
        )
        smoke = retriever.retrieve(subjects[0], env, "public policy background", k=3)

        manifest = {
            "schema_version": "1.1",
            "corpus_version": "synthetic-v2",
            "collection": collection,
            "vector_db": "qdrant-local",
            "index_path": str(index_dir.resolve().relative_to(PROJECT_ROOT)),
            "embedding_model": encoder.model_name,
            "embedding_dimension": encoder.dim,
            "device": "cpu",
            "n_chunks": len(chunks),
            "payload_indexes": [name for name, _ in payload_indexes],
            "effective_payload_indexes": effective_payload_indexes,
            "payload_index_note": (
                "Qdrant local accepted create_payload_index but does not implement payload indexes"
                if len(effective_payload_indexes) != len(payload_indexes)
                else "all requested payload indexes are active"
            ),
            "vocabulary_violations": 0,
            "l2_differential": l2,
            "query_smoke": {
                "subject": subjects[0].get("sub"),
                "query": "public policy background",
                "retrieved_chunk_ids": smoke.chunk_ids,
            },
            "source_sha256": {
                "chunks.jsonl": _sha256(chunk_path),
                "docs.jsonl": _sha256(doc_path),
                "subjects.json": _sha256(subject_path),
            },
        }
        manifest_path = index_dir / "ingestion_manifest.json"
        temporary = manifest_path.with_suffix(".json.tmp")
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
        temporary.replace(manifest_path)
        return manifest
    finally:
        client.close()
