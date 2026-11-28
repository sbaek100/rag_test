"""Policy Decision Point (PDP) client and reference predicate (owner: claude, C-10).

Two ways to evaluate ``src/control_plane/policy/n2sf.rego``:

* :class:`OPAClient` -- calls the real OPA engine, either the ``opa eval`` CLI
  (no server, ~tens of ms per call, fine for tests) or an OPA HTTP server
  (``opa run --server --addr 127.0.0.1:8181``, sub-millisecond, used for the
  latency experiments). Port 8181 is outside the forbidden list in
  RESEARCH_RULES.md; check ``ss -tln`` before starting a server.
* :func:`reference_decision` / :func:`reference_allow_chunk` -- a pure-Python
  re-implementation of the same policy. It is NOT used on the hot path; it is
  the oracle for the differential tests that discharge Theorem 1 assumption
  (ii) (filter faithfulness), see paper/01_problem_definition.md §7.

Contract: docs/contracts/policy_eval_contract.md. Python 3.9 compatible.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

POLICY_VERSION = "n2sf-1.0"
LEVELS = {"O": 0, "S": 1, "C": 2}

REPO_ROOT = Path(__file__).resolve().parents[2]
POLICY_DIR = Path(__file__).resolve().parent / "policy"
DEFAULT_OPA_BIN = REPO_ROOT / "bin" / "opa"
DEFAULT_OPA_URL = "http://127.0.0.1:8181"


# --------------------------------------------------------------------------- #
# Types
# --------------------------------------------------------------------------- #


@dataclass
class Constraints:
    """What the filter compiler (C-11) consumes. Mirrors ``decision.constraints``."""

    max_classification_level: int
    departments: List[str]
    need_to_know: List[str]
    cross_department_read_up: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "max_classification_level": self.max_classification_level,
            "departments": list(self.departments),
            "need_to_know": list(self.need_to_know),
            "cross_department_read_up": self.cross_department_read_up,
        }


@dataclass
class Decision:
    allow: bool
    constraints: Optional[Constraints]
    deny_reasons: List[str]
    policy_version: str
    eval_ms: float
    engine: str  # "opa-cli" | "opa-http" | "reference"
    raw: Optional[Dict[str, Any]] = field(default=None, repr=False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "allow": self.allow,
            "constraints": self.constraints.to_dict() if self.constraints else None,
            "deny_reasons": list(self.deny_reasons),
            "policy_version": self.policy_version,
            "eval_ms": self.eval_ms,
            "engine": self.engine,
        }


class PDPError(Exception):
    """OPA binary/server missing or returned an unexpected document."""


# --------------------------------------------------------------------------- #
# Config loading
# --------------------------------------------------------------------------- #


def load_policy_config(path: Optional[Path] = None) -> Dict[str, Any]:
    """Return ``data.config`` from ``policy/data.json``."""
    p = Path(path) if path else POLICY_DIR / "data.json"
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)["config"]


def build_input(subject: Dict[str, Any], env: Dict[str, Any], action: str = "retrieve",
                chunk: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Assemble the PDP ``input`` document (contract §2)."""
    doc: Dict[str, Any] = {"subject": subject, "env": env, "action": action}
    if chunk is not None:
        doc["chunk"] = chunk
    return doc


# --------------------------------------------------------------------------- #
# Reference predicate (pure Python oracle)
# --------------------------------------------------------------------------- #


def _subject_level(subject: Dict[str, Any]) -> Optional[int]:
    lvl = subject.get("clearance_level", None)
    sym = subject.get("clearance", None)
    if isinstance(lvl, bool):  # bool is a subclass of int; reject explicitly
        return None
    if isinstance(lvl, (int, float)):
        if lvl not in (0, 1, 2):
            return None
        if sym in LEVELS and LEVELS[sym] != lvl:
            return None  # conflicting claims
        return int(lvl)
    if lvl is None and sym in LEVELS:
        return LEVELS[sym]
    return None


def _subject_departments(subject: Dict[str, Any], config: Dict[str, Any]) -> List[str]:
    deps = set()
    d = subject.get("department")
    if isinstance(d, str):
        deps.add(d)
    for x in subject.get("departments", []) or []:
        if isinstance(x, str):
            deps.add(x)
    deps.add(config["general_department"])
    return sorted(deps)


def _subject_tags(subject: Dict[str, Any]) -> List[str]:
    return sorted({t for t in (subject.get("need_to_know") or []) if isinstance(t, str)})


def reference_decision(subject: Dict[str, Any], env: Dict[str, Any], action: str = "retrieve",
                       config: Optional[Dict[str, Any]] = None) -> Decision:
    """Pure-Python twin of ``data.n2sf.decision``."""
    cfg = config or load_policy_config()
    t0 = time.perf_counter()
    reasons: List[str] = []
    if action != "retrieve":
        reasons.append("action_not_retrieve")
    if env.get("network") not in cfg["allowed_networks"]:
        reasons.append("env_network_not_allowed")
    level = _subject_level(subject)
    if level is None:
        reasons.append("clearance_missing_or_conflicting")
    allow = not reasons
    constraints = None
    if allow:
        constraints = Constraints(
            max_classification_level=int(level),  # type: ignore[arg-type]
            departments=_subject_departments(subject, cfg),
            need_to_know=_subject_tags(subject),
            cross_department_read_up=bool(cfg.get("cross_department_read_up", False)),
        )
    return Decision(
        allow=allow,
        constraints=constraints,
        deny_reasons=sorted(reasons),
        policy_version=POLICY_VERSION,
        eval_ms=(time.perf_counter() - t0) * 1000.0,
        engine="reference",
    )


def reference_allow_chunk(subject: Dict[str, Any], env: Dict[str, Any], chunk: Dict[str, Any],
                          action: str = "retrieve", config: Optional[Dict[str, Any]] = None) -> bool:
    """Pure-Python twin of ``data.n2sf.allow_chunk`` (Def. 2, Pi_N2SF)."""
    cfg = config or load_policy_config()
    d = reference_decision(subject, env, action, cfg)
    if not d.allow or d.constraints is None:
        return False
    c = d.constraints
    lvl = chunk.get("classification_level")
    if not isinstance(lvl, int) or isinstance(lvl, bool):
        return False
    tags_ok = set(chunk.get("need_to_know") or []) <= set(c.need_to_know)
    if not tags_ok or lvl > c.max_classification_level:
        return False
    if chunk.get("department") in c.departments:
        return True
    if cfg.get("cross_department_read_up", False):
        return lvl <= int(cfg.get("cross_department_max_level", 0))
    return False


def authorized_set(subject: Dict[str, Any], env: Dict[str, Any], chunks: Iterable[Dict[str, Any]],
                   config: Optional[Dict[str, Any]] = None, id_key: str = "chunk_id") -> List[str]:
    """A(s,e) over an iterable of chunk metadata dicts, by the reference predicate."""
    cfg = config or load_policy_config()
    return [c[id_key] for c in chunks if reference_allow_chunk(subject, env, c, config=cfg)]


# --------------------------------------------------------------------------- #
# OPA client
# --------------------------------------------------------------------------- #


def find_opa_binary() -> Optional[Path]:
    """``$OPA_BIN`` > ``<repo>/bin/opa`` > ``opa`` on PATH."""
    for cand in (os.environ.get("OPA_BIN"), str(DEFAULT_OPA_BIN), shutil.which("opa")):
        if cand and Path(cand).is_file() and os.access(cand, os.X_OK):
            return Path(cand)
    return None


def _parse_decision(doc: Dict[str, Any], eval_ms: float, engine: str) -> Decision:
    try:
        cons = doc["constraints"]
        constraints = None
        if cons is not None:
            constraints = Constraints(
                max_classification_level=int(cons["max_classification_level"]),
                departments=list(cons["departments"]),
                need_to_know=list(cons["need_to_know"]),
                cross_department_read_up=bool(cons.get("cross_department_read_up", False)),
            )
        return Decision(
            allow=bool(doc["allow"]),
            constraints=constraints,
            deny_reasons=list(doc.get("deny_reasons", [])),
            policy_version=str(doc["policy_version"]),
            eval_ms=eval_ms,
            engine=engine,
            raw=doc,
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise PDPError("malformed decision document: %r (%s)" % (doc, exc)) from exc


class OPAClient:
    """Evaluate the N2SF policy with the real OPA engine.

    ``mode="cli"`` shells out to ``opa eval`` (stateless, slow, no server).
    ``mode="http"`` posts to a running OPA server at ``url``.
    """

    def __init__(self, mode: str = "cli", opa_bin: Optional[Path] = None,
                 policy_dir: Optional[Path] = None, url: str = DEFAULT_OPA_URL,
                 timeout_s: float = 10.0) -> None:
        if mode not in ("cli", "http"):
            raise ValueError("mode must be 'cli' or 'http'")
        self.mode = mode
        self.policy_dir = Path(policy_dir) if policy_dir else POLICY_DIR
        self.url = url.rstrip("/")
        self.timeout_s = timeout_s
        self.opa_bin = Path(opa_bin) if opa_bin else find_opa_binary()
        if mode == "cli" and self.opa_bin is None:
            raise PDPError("OPA binary not found; run bin/fetch_opa.sh or set $OPA_BIN")

    # -- low level -----------------------------------------------------------

    def _eval_cli(self, query: str, input_doc: Dict[str, Any]) -> Any:
        cmd = [
            str(self.opa_bin), "eval",
            "-d", str(self.policy_dir / "n2sf.rego"),
            "-d", str(self.policy_dir / "data.json"),
            "--stdin-input", "--format", "json", query,
        ]
        proc = subprocess.run(
            cmd, input=json.dumps(input_doc).encode("utf-8"),
            capture_output=True, timeout=self.timeout_s, check=False,
        )
        if proc.returncode != 0:
            raise PDPError("opa eval failed: %s" % proc.stderr.decode("utf-8", "replace"))
        out = json.loads(proc.stdout.decode("utf-8"))
        results = out.get("result", [])
        if not results or not results[0].get("expressions"):
            return None
        return results[0]["expressions"][0]["value"]

    def _eval_http(self, path: str, input_doc: Dict[str, Any]) -> Any:
        req = urllib.request.Request(
            self.url + "/v1/data/" + path,
            data=json.dumps({"input": input_doc}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise PDPError("OPA server unreachable at %s: %s" % (self.url, exc)) from exc
        return body.get("result")

    def _eval(self, rule: str, input_doc: Dict[str, Any]) -> Any:
        if self.mode == "cli":
            return self._eval_cli("data.n2sf." + rule, input_doc)
        return self._eval_http("n2sf/" + rule, input_doc)

    # -- public --------------------------------------------------------------

    def decide(self, subject: Dict[str, Any], env: Dict[str, Any], action: str = "retrieve") -> Decision:
        """``data.n2sf.decision`` for (subject, env). One call per query on the hot path."""
        doc = build_input(subject, env, action)
        t0 = time.perf_counter()
        value = self._eval("decision", doc)
        eval_ms = (time.perf_counter() - t0) * 1000.0
        if not isinstance(value, dict):
            raise PDPError("decision undefined for input %r" % doc)
        return _parse_decision(value, eval_ms, "opa-" + self.mode)

    def allow_chunk(self, subject: Dict[str, Any], env: Dict[str, Any], chunk: Dict[str, Any],
                    action: str = "retrieve") -> bool:
        """``data.n2sf.allow_chunk``; differential testing only."""
        value = self._eval("allow_chunk", build_input(subject, env, action, chunk))
        return bool(value) if value is not None else False

    def push_policy(self) -> None:
        """HTTP mode only: upload policy + data to the server (idempotent)."""
        if self.mode != "http":
            return
        rego = (self.policy_dir / "n2sf.rego").read_text(encoding="utf-8")
        req = urllib.request.Request(self.url + "/v1/policies/n2sf", data=rego.encode("utf-8"),
                                     headers={"Content-Type": "text/plain"}, method="PUT")
        urllib.request.urlopen(req, timeout=self.timeout_s).read()
        cfg = load_policy_config(self.policy_dir / "data.json")
        req = urllib.request.Request(self.url + "/v1/data/config", data=json.dumps(cfg).encode("utf-8"),
                                     headers={"Content-Type": "application/json"}, method="PUT")
        urllib.request.urlopen(req, timeout=self.timeout_s).read()


# --------------------------------------------------------------------------- #
# Differential test helper (Theorem 1, assumption (ii), level 1: PDP vs oracle)
# --------------------------------------------------------------------------- #


def differential_check(client: OPAClient, subjects: Sequence[Dict[str, Any]], env: Dict[str, Any],
                       chunks: Sequence[Dict[str, Any]], config: Optional[Dict[str, Any]] = None
                       ) -> List[Dict[str, Any]]:
    """Compare OPA ``allow_chunk`` with :func:`reference_allow_chunk` on every
    (subject, chunk) pair. Returns the list of mismatches (empty == faithful)."""
    cfg = config or load_policy_config()
    mismatches: List[Dict[str, Any]] = []
    for s in subjects:
        for c in chunks:
            opa = client.allow_chunk(s, env, c)
            ref = reference_allow_chunk(s, env, c, config=cfg)
            if opa != ref:
                mismatches.append({"subject": s.get("sub"), "chunk": c.get("chunk_id"), "opa": opa, "reference": ref})
    return mismatches
