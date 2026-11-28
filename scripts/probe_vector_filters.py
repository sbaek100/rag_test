"""Probe Filter AST support in persistent Chroma and local-mode Qdrant.

The probe uses tiny deterministic vectors instead of an embedding model. It never
binds a port and writes both embedded indexes below ``data/index``.
"""

import json
import statistics
import sys
import time
from importlib import metadata
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

# Chroma 1.5.9 requires SQLite >= 3.35, while the host Python links 3.34.1.
# Keep the compatibility library isolated inside this project's virtualenv.
import pysqlite3

sys.modules["sqlite3"] = pysqlite3
import chromadb
from qdrant_client import QdrantClient, models


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INDEX_ROOT = PROJECT_ROOT / "data" / "index" / "x10_filter_probe"
CHROMA_PATH = INDEX_ROOT / "chroma"
QDRANT_PATH = INDEX_ROOT / "qdrant"
COLLECTION_NAME = "x10_filter_probe"
VECTOR = [1.0, 0.0, 0.0, 0.0]
RECORDS = (
    {
        "id": "p0",
        "classification_level": 0,
        "department": "FINANCE",
        "status": "active",
        "need_to_know": [],
    },
    {
        "id": "p1",
        "classification_level": 1,
        "department": "GENERAL",
        "status": "active",
        "need_to_know": ["PROJ_ALPHA"],
    },
    {
        "id": "p2",
        "classification_level": 2,
        "department": "DEFENSE",
        "status": "inactive",
        "need_to_know": ["PROJ_ALPHA", "PROJ_BETA"],
    },
    {
        "id": "p3",
        "classification_level": 1,
        "department": "HEALTH",
        "status": "inactive",
        "need_to_know": ["PROJ_BETA"],
    },
)


def _percentile(values: Sequence[float], percentile: float) -> float:
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int(round((len(ordered) - 1) * percentile))))
    return ordered[index]


def _benchmark(call: Callable[[], Any], repetitions: int = 100) -> Dict[str, float]:
    call()
    durations = []
    for _ in range(repetitions):
        started = time.perf_counter()
        call()
        durations.append((time.perf_counter() - started) * 1000.0)
    return {
        "repetitions": repetitions,
        "median_ms": round(statistics.median(durations), 4),
        "p95_ms": round(_percentile(durations, 0.95), 4),
    }


def _error_text(error: Exception) -> str:
    return "{}: {}".format(type(error).__name__, error)


def _checked_ids(actual: Sequence[str], expected: Sequence[str], label: str) -> List[str]:
    actual_sorted = sorted(actual)
    expected_sorted = sorted(expected)
    if actual_sorted != expected_sorted:
        raise AssertionError(
            "{} returned {}; expected {}".format(label, actual_sorted, expected_sorted)
        )
    return actual_sorted


def _chroma_query(collection: Any, where: Dict[str, Any]) -> List[str]:
    result = collection.query(
        query_embeddings=[VECTOR],
        n_results=len(RECORDS),
        where=where,
        include=["metadatas"],
    )
    return list(result["ids"][0])


def probe_chroma() -> Dict[str, Any]:
    CHROMA_PATH.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    for name in (COLLECTION_NAME, COLLECTION_NAME + "_arrays"):
        try:
            client.delete_collection(name=name)
        except Exception:
            pass

    collection = client.create_collection(name=COLLECTION_NAME)
    collection.add(
        ids=[record["id"] for record in RECORDS],
        embeddings=[VECTOR for _ in RECORDS],
        documents=[record["id"] for record in RECORDS],
        metadatas=[
            {
                "classification_level": record["classification_level"],
                "department": record["department"],
                "status": record["status"],
            }
            for record in RECORDS
        ],
    )

    filters = {
        "eq": ({"department": {"$eq": "FINANCE"}}, ["p0"]),
        "lte": ({"classification_level": {"$lte": 1}}, ["p0", "p1", "p3"]),
        "in": ({"department": {"$in": ["FINANCE", "GENERAL"]}}, ["p0", "p1"]),
        "and": (
            {
                "$and": [
                    {"classification_level": {"$lte": 1}},
                    {"department": {"$in": ["FINANCE", "GENERAL"]}},
                ]
            },
            ["p0", "p1"],
        ),
        "or": (
            {
                "$or": [
                    {"department": {"$eq": "DEFENSE"}},
                    {"department": {"$eq": "HEALTH"}},
                ]
            },
            ["p2", "p3"],
        ),
    }
    operator_results = {}
    for operator, (where, expected) in filters.items():
        ids = _checked_ids(_chroma_query(collection, where), expected, "chroma " + operator)
        operator_results[operator] = {"native": True, "ids": ids}

    array_collection = client.create_collection(name=COLLECTION_NAME + "_arrays")
    array_error = None
    try:
        array_collection.add(
            ids=[record["id"] for record in RECORDS],
            embeddings=[VECTOR for _ in RECORDS],
            documents=[record["id"] for record in RECORDS],
            metadatas=[{"need_to_know": record["need_to_know"]} for record in RECORDS],
        )
    except Exception as error:
        array_error = _error_text(error)

    eq_empty = {"native": False, "ids": [], "error": array_error}
    subset_direct = {"native": False, "ids": [], "error": array_error}
    subset_compiled = {"supported": False, "ids": [], "error": array_error}
    if array_error is None:
        try:
            ids = _chroma_query(
                array_collection, {"need_to_know": {"$eq": []}}
            )
            eq_empty = {
                "native": True,
                "ids": _checked_ids(ids, ["p0"], "chroma eq []"),
                "error": None,
            }
        except Exception as error:
            eq_empty["error"] = _error_text(error)

        try:
            ids = _chroma_query(
                array_collection,
                {"need_to_know": {"$subset_of": ["PROJ_ALPHA"]}},
            )
            subset_direct = {
                "native": True,
                "ids": _checked_ids(ids, ["p0", "p1"], "chroma subset_of"),
                "error": None,
            }
        except Exception as error:
            subset_direct["error"] = _error_text(error)

        try:
            # With a finite global tag vocabulary, excluding every forbidden tag
            # is equivalent to subset_of for contract-valid records.
            ids = _chroma_query(
                array_collection,
                {"need_to_know": {"$not_contains": "PROJ_BETA"}},
            )
            subset_compiled = {
                "supported": True,
                "ids": _checked_ids(
                    ids, ["p0", "p1"], "chroma compiled subset_of"
                ),
                "error": None,
            }
        except Exception as error:
            subset_compiled["error"] = _error_text(error)

    operator_results["subset_of"] = subset_direct
    operator_results["eq_empty_list"] = eq_empty
    composite_filter = filters["and"][0]
    return {
        "version": metadata.version("chromadb"),
        "mode": "PersistentClient",
        "index_path": str(CHROMA_PATH.relative_to(PROJECT_ROOT)),
        "metadata_array_ingestion": array_error is None,
        "metadata_array_error": array_error,
        "operators": operator_results,
        "subset_of_finite_vocabulary_compilation": subset_compiled,
        "latency_smoke": _benchmark(
            lambda: _chroma_query(collection, composite_filter)
        ),
    }


def _qdrant_query(client: QdrantClient, query_filter: models.Filter) -> List[str]:
    result = client.query_points(
        collection_name=COLLECTION_NAME,
        query=VECTOR,
        query_filter=query_filter,
        limit=len(RECORDS),
        with_payload=True,
        with_vectors=False,
    )
    return [str(point.payload["doc_id"]) for point in result.points]


def probe_qdrant() -> Dict[str, Any]:
    QDRANT_PATH.mkdir(parents=True, exist_ok=True)
    client = QdrantClient(path=str(QDRANT_PATH))
    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(size=len(VECTOR), distance=models.Distance.COSINE),
    )
    client.upsert(
        collection_name=COLLECTION_NAME,
        wait=True,
        points=[
            models.PointStruct(
                id=index,
                vector=VECTOR,
                payload={
                    "doc_id": record["id"],
                    "classification_level": record["classification_level"],
                    "department": record["department"],
                    "status": record["status"],
                    "need_to_know": record["need_to_know"],
                },
            )
            for index, record in enumerate(RECORDS)
        ],
    )

    filters = {
        "eq": (
            models.Filter(
                must=[
                    models.FieldCondition(
                        key="department", match=models.MatchValue(value="FINANCE")
                    )
                ]
            ),
            ["p0"],
        ),
        "lte": (
            models.Filter(
                must=[
                    models.FieldCondition(
                        key="classification_level", range=models.Range(lte=1)
                    )
                ]
            ),
            ["p0", "p1", "p3"],
        ),
        "in": (
            models.Filter(
                must=[
                    models.FieldCondition(
                        key="department",
                        match=models.MatchAny(any=["FINANCE", "GENERAL"]),
                    )
                ]
            ),
            ["p0", "p1"],
        ),
        "and": (
            models.Filter(
                must=[
                    models.FieldCondition(
                        key="classification_level", range=models.Range(lte=1)
                    ),
                    models.FieldCondition(
                        key="department",
                        match=models.MatchAny(any=["FINANCE", "GENERAL"]),
                    ),
                ]
            ),
            ["p0", "p1"],
        ),
        "or": (
            models.Filter(
                should=[
                    models.FieldCondition(
                        key="department", match=models.MatchValue(value="DEFENSE")
                    ),
                    models.FieldCondition(
                        key="department", match=models.MatchValue(value="HEALTH")
                    ),
                ]
            ),
            ["p2", "p3"],
        ),
    }
    operator_results = {}
    for operator, (query_filter, expected) in filters.items():
        ids = _checked_ids(
            _qdrant_query(client, query_filter), expected, "qdrant " + operator
        )
        operator_results[operator] = {"native": True, "ids": ids}

    empty_filter = models.Filter(
        must=[
            models.IsEmptyCondition(
                is_empty=models.PayloadField(key="need_to_know")
            )
        ]
    )
    empty_ids = _checked_ids(
        _qdrant_query(client, empty_filter), ["p0"], "qdrant eq [] via is_empty"
    )
    operator_results["eq_empty_list"] = {
        "native": True,
        "ids": empty_ids,
        "note": "is_empty also matches missing/null; the contract requires the field",
    }

    # Qdrant has no direct subset predicate. With the finite tag vocabulary from
    # the policy compiler, reject points containing any forbidden tag.
    subset_filter = models.Filter(
        must_not=[
            models.FieldCondition(
                key="need_to_know",
                match=models.MatchAny(any=["PROJ_BETA"]),
            )
        ]
    )
    subset_ids = _checked_ids(
        _qdrant_query(client, subset_filter),
        ["p0", "p1"],
        "qdrant compiled subset_of",
    )
    operator_results["subset_of"] = {
        "native": False,
        "ids": [],
        "error": "No direct subset_of condition in qdrant-client models",
    }
    return {
        "version": metadata.version("qdrant-client"),
        "mode": "local path",
        "index_path": str(QDRANT_PATH.relative_to(PROJECT_ROOT)),
        "metadata_array_ingestion": True,
        "operators": operator_results,
        "subset_of_finite_vocabulary_compilation": {
            "supported": True,
            "ids": subset_ids,
            "error": None,
        },
        "latency_smoke": _benchmark(
            lambda: _qdrant_query(client, filters["and"][0])
        ),
    }


def main() -> int:
    INDEX_ROOT.mkdir(parents=True, exist_ok=True)
    report = {
        "probe": "X-10 Filter AST native support",
        "python_compatibility": "3.9",
        "embedding": "fixed 4D vectors; no model, GPU, network, or port",
        "databases": {
            "chroma": probe_chroma(),
            "qdrant": probe_qdrant(),
        },
    }
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
