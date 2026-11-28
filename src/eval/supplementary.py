"""Retrieval-only E1/E2 support for protocol v0.5 section 5A."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.request import ProxyHandler, build_opener

from qdrant_client import QdrantClient, models

from src.baselines.pipelines import compile_document_constraints
from src.control_plane.filter_backend.qdrant import QdrantFilterBackend
from src.control_plane.filter_compiler import compile_constraints
from src.control_plane.pdp import Decision, authorized_set, reference_decision


ROOT = Path(__file__).resolve().parents[2]
QDRANT_VERSION = "1.15.5"
QDRANT_SOURCE_URL = (
    "https://github.com/qdrant/qdrant/releases/download/v1.15.5/"
    "qdrant-x86_64-unknown-linux-musl.tar.gz"
)
PAYLOAD_INDEXES = {
    "classification_level": models.PayloadSchemaType.INTEGER,
    "department": models.PayloadSchemaType.KEYWORD,
    "need_to_know": models.PayloadSchemaType.KEYWORD,
    "max_level": models.PayloadSchemaType.INTEGER,
    "departments": models.PayloadSchemaType.KEYWORD,
    "need_to_know_union": models.PayloadSchemaType.KEYWORD,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def augment_payloads(chunks: Sequence[Dict[str, Any]],
                     docs: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    doc_map = {doc["doc_id"]: doc for doc in docs}
    if len(doc_map) != len(docs):
        raise ValueError("duplicate document ID")
    output = []
    for chunk in chunks:
        doc = doc_map.get(chunk["doc_id"])
        if doc is None or chunk["chunk_id"] not in doc["chunk_ids"]:
            raise ValueError("chunk/document membership mismatch")
        value = dict(chunk)
        value.update(max_level=doc["max_level"], departments=list(doc["departments"]),
                     need_to_know_union=list(doc["need_to_know_union"]))
        output.append(value)
    return output


def retrieve_vectors(index_dir: Path, collection: str,
                     expected_ids: Sequence[str]) -> List[Tuple[Any, List[float]]]:
    client = QdrantClient(path=str(index_dir))
    found: Dict[str, Tuple[Any, List[float]]] = {}
    try:
        offset = None
        while True:
            points, offset = client.scroll(collection, offset=offset, limit=256,
                                           with_payload=["chunk_id"], with_vectors=True)
            for point in points:
                vector = point.vector
                if not isinstance(vector, list):
                    raise ValueError("named or missing vectors are unsupported")
                found[str(point.payload["chunk_id"])] = (point.id, [float(x) for x in vector])
            if offset is None:
                break
    finally:
        client.close()
    if set(found) != set(expected_ids):
        raise ValueError("local vector index IDs differ from corpus")
    return [found[chunk_id] for chunk_id in expected_ids]


def upload_collection(client: Any, collection: str, payloads: Sequence[Dict[str, Any]],
                      vectors: Sequence[Tuple[Any, Sequence[float]]], batch_size: int = 128,
                      require_indexes: bool = True) -> None:
    if len(payloads) != len(vectors) or not vectors:
        raise ValueError("payload/vector cardinality mismatch")
    dim = len(vectors[0][1])
    if client.collection_exists(collection):
        client.delete_collection(collection)
    client.create_collection(collection, vectors_config=models.VectorParams(
        size=dim, distance=models.Distance.COSINE))
    for start in range(0, len(payloads), batch_size):
        batch = [models.PointStruct(id=vectors[i][0], vector=list(vectors[i][1]),
                                    payload=dict(payloads[i]))
                 for i in range(start, min(start + batch_size, len(payloads)))]
        client.upsert(collection, batch, wait=True)
    if require_indexes:
        for name, schema in PAYLOAD_INDEXES.items():
            client.create_payload_index(collection, name, field_schema=schema, wait=True)
    if client.count(collection, exact=True).count != len(payloads):
        raise RuntimeError("server point count mismatch")
    if require_indexes:
        schema = client.get_collection(collection).payload_schema
        missing = sorted(set(PAYLOAD_INDEXES) - set(schema))
        if missing:
            raise RuntimeError("payload indexes are not active: {}".format(missing))


class QdrantServer:
    """Own a project-local Qdrant process and never reuse another listener."""

    def __init__(self, binary: Path, storage: Path, http_port: int = 6337,
                 grpc_port: int = 6338) -> None:
        self.binary = Path(binary).resolve()
        self.storage = Path(storage).resolve()
        if self.binary != (ROOT / "bin/qdrant").resolve():
            raise ValueError("Qdrant binary must be bin/qdrant")
        index_root = (ROOT / "data/index").resolve()
        if index_root not in self.storage.parents:
            raise ValueError("Qdrant storage must be under data/index")
        forbidden = {80, 443, 8080, 5432, 6379, 8000, 9443, 9445}
        if http_port in forbidden or grpc_port in forbidden:
            raise ValueError("forbidden port")
        self.http_port, self.grpc_port = http_port, grpc_port
        self.url = "http://127.0.0.1:{}".format(http_port)
        self.process = None
        self.log = None
        self.opener = build_opener(ProxyHandler({}))

    @staticmethod
    def _listeners() -> str:
        result = subprocess.run(["ss", "-tlnp"], capture_output=True, text=True,
                                check=True, timeout=10)
        if result.stderr.strip():
            raise RuntimeError("ss listener inspection failed: {}".format(
                result.stderr.strip()))
        if not result.stdout.lstrip().startswith("State"):
            raise RuntimeError("ss listener inspection returned unexpected output")
        return result.stdout

    def start(self) -> "QdrantServer":
        if not self.binary.is_file() or not os.access(str(self.binary), os.X_OK):
            raise FileNotFoundError("bin/qdrant is missing; run bin/fetch_qdrant.sh")
        listing = self._listeners()
        for port in (self.http_port, self.grpc_port):
            if any(len(line.split()) >= 4 and line.split()[3].rsplit(":", 1)[-1] == str(port)
                   for line in listing.splitlines()[1:]):
                raise RuntimeError("Qdrant port {} is already occupied".format(port))
        self.storage.mkdir(parents=True, exist_ok=True)
        self.log = (self.storage / "qdrant-server.log").open("ab")
        env = {key: os.environ[key] for key in ("PATH", "LANG", "LC_ALL", "TZ")
               if key in os.environ}
        env.update(
            QDRANT__SERVICE__HOST="127.0.0.1",
            QDRANT__SERVICE__HTTP_PORT=str(self.http_port),
            QDRANT__SERVICE__GRPC_PORT=str(self.grpc_port),
            QDRANT__STORAGE__STORAGE_PATH=str(self.storage / "storage"),
            QDRANT__STORAGE__SNAPSHOTS_PATH=str(self.storage / "snapshots"),
            QDRANT__TELEMETRY_DISABLED="true",
        )
        started = time.monotonic()
        try:
            self.process = subprocess.Popen([str(self.binary)], cwd=str(self.storage), env=env,
                                            stdout=self.log, stderr=subprocess.STDOUT)
            while time.monotonic() - started < 30:
                if self.process.poll() is not None:
                    raise RuntimeError("owned Qdrant exited before readiness")
                listeners = self._listeners()
                owned = any(len(line.split()) >= 4
                            and line.split()[3].rsplit(":", 1)[-1] == str(self.http_port)
                            and "pid={}".format(self.process.pid) in line
                            for line in listeners.splitlines()[1:])
                if owned:
                    try:
                        with self.opener.open(self.url + "/readyz", timeout=0.5) as response:
                            if response.status == 200:
                                self.startup_ms = (time.monotonic() - started) * 1000.0
                                return self
                    except OSError:
                        pass
                time.sleep(0.1)
            raise RuntimeError("owned Qdrant readiness timeout")
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        if self.log is not None:
            self.log.close()


def query_filter(system: str, decision: Decision, backend: QdrantFilterBackend,
                 config: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Any]:
    if system == "naive":
        return None, None
    if not decision.allow or decision.constraints is None:
        return None, models.Filter(must=[models.HasIdCondition(has_id=[])])
    ast = (compile_document_constraints(decision.constraints, config) if system == "doclevel"
           else compile_constraints(decision.constraints, config))
    return ast, backend.translate(ast)


def reference_allow_document(document: Dict[str, Any], constraints: Any,
                             config: Dict[str, Any]) -> bool:
    """Independent predicate for the aggregate-label document lift."""
    if document.get("max_level", 3) > constraints.max_classification_level:
        return False
    if not set(document.get("need_to_know_union") or []) <= set(constraints.need_to_know):
        return False
    if set(document.get("departments") or []) <= set(constraints.departments):
        return True
    return (bool(constraints.cross_department_read_up)
            and document.get("max_level", 3) <= int(config.get("cross_department_max_level", 0)))


def document_pool_differential(client: Any, collection: str,
                               documents: Sequence[Dict[str, Any]],
                               subjects: Sequence[Dict[str, Any]],
                               configs: Dict[str, Dict[str, Any]],
                               page: int = 512) -> List[Dict[str, Any]]:
    """Compare backend document pools with an independent aggregate predicate."""
    backend = QdrantFilterBackend.from_policy_config(configs["strict"])
    report = []
    counts: Dict[Tuple[str, str], int] = {}
    for mode in ("strict", "relaxed"):
        config = configs[mode]
        for subject in subjects:
            decision = reference_decision(subject, subject["env"], config=config)
            if not decision.allow or decision.constraints is None:
                ast = None
                expected = set()
                actual = set()
            else:
                ast = compile_document_constraints(decision.constraints, config)
                expected = {doc["doc_id"] for doc in documents
                            if reference_allow_document(doc, decision.constraints, config)}
                actual = set()
                offset = None
                while True:
                    points, offset = client.scroll(
                        collection_name=collection, limit=page, offset=offset,
                        scroll_filter=backend.translate(ast), with_payload=["doc_id"],
                        with_vectors=False)
                    actual.update(str(point.payload["doc_id"]) for point in points)
                    if offset is None:
                        break
            counts[(mode, subject["sub"])] = len(actual)
            report.append(dict(
                subject=subject["sub"], mode=mode, filter_ast=ast,
                reference_documents=len(expected), backend_documents=len(actual),
                only_backend=sorted(actual - expected)[:20],
                only_reference=sorted(expected - actual)[:20],
            ))
    for row in report:
        if row["mode"] == "relaxed":
            row["relaxed_minus_strict"] = (
                row["backend_documents"] - counts[("strict", row["subject"])])
    return report


def search_once(client: Any, collection: str, vector: Sequence[float], system: str,
                decision: Decision, backend: QdrantFilterBackend, config: Dict[str, Any],
                k: int = 8, exact: bool = False) -> Dict[str, Any]:
    started = time.perf_counter()
    ast, qfilter = query_filter(system, decision, backend, config)
    compile_ms = (time.perf_counter() - started) * 1000.0
    started = time.perf_counter()
    response = client.query_points(collection, query=list(vector), query_filter=qfilter, limit=k,
                                   with_payload=True,
                                   search_params=models.SearchParams(exact=True) if exact else None)
    search_ms = (time.perf_counter() - started) * 1000.0
    payloads = [dict(point.payload) for point in response.points]
    return dict(filter_ast=ast, payloads=payloads,
                chunk_ids=[str(p["chunk_id"]) for p in payloads],
                scores=[float(point.score) for point in response.points],
                filter_compile_ms=compile_ms, search_ms=search_ms)


def policy_metrics(query: Dict[str, Any], payloads: Sequence[Dict[str, Any]],
                   subject: Dict[str, Any], chunks: Sequence[Dict[str, Any]],
                   config: Dict[str, Any], authorized_ids: Optional[Sequence[str]] = None,
                   chunk_map: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Any]:
    authorized = (set(authorized_ids) if authorized_ids is not None else
                  set(authorized_set(subject, subject["env"], chunks, config=config)))
    retrieved = {p["chunk_id"] for p in payloads}
    targets = set(query["target_chunk_ids"])
    chunk_map = chunk_map or {c["chunk_id"]: c for c in chunks}
    fixed_o = {cid for cid in targets if chunk_map[cid]["classification"] == "O"}
    policy_o = fixed_o & authorized
    unauthorized = retrieved - authorized
    subject_depts = {subject["department"], "GENERAL"} | set(subject.get("departments") or [])
    cross_sc = {p["chunk_id"] for p in payloads
                if p["classification"] in ("S", "C") and p["department"] not in subject_depts}
    return dict(
        unauthorized_retrieved_count=len(unauthorized),
        unauthorized_retrieved_ids=sorted(unauthorized),
        unauthorized_S_retrieved=sum(chunk_map[cid]["classification"] in ("S", "C")
                                     for cid in unauthorized),
        cross_department_SC_retrieved_count=len(cross_sc),
        cross_department_SC_retrieved_ids=sorted(cross_sc),
        valid_O_retrieved_policy=len(retrieved & policy_o),
        available_O_policy=len(policy_o),
        recall_O_policy=(len(retrieved & policy_o) / len(policy_o) if policy_o else None),
        valid_O_retrieved_fixed=len(retrieved & fixed_o),
        available_O_fixed=len(fixed_o),
        recall_O_fixed=(len(retrieved & fixed_o) / len(fixed_o) if fixed_o else None),
        has_cross_department_O_target=any(
            chunk_map[cid]["classification"] == "O"
            and chunk_map[cid]["department"] not in subject_depts for cid in targets),
    )
