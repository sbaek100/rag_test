#!/usr/bin/env python3
"""Independent reference decision for experiment X-6x A (plans/x6x_supplementary_experiments.md).

Written only from the manuscript's policy text (Eq. 1 and the relaxed rule in
section 3.2) and the ingestion contract. It deliberately imports nothing from
``src/`` so that it cannot share a translation error with the compiler, the
PDP wrapper, or the leak detector.

    Pi(s, c, e) = psi(e) AND l(c) <= l(s) AND dept(c) in D(s) AND tags(c) subset_of T(s)
    relaxed:      dept(c) in D(s) is replaced by (dept(c) in D(s) OR l(c) = O)

D(s) is the subject's own department plus GENERAL. psi(e) holds iff the
network is "internal". A chunk label that violates the ingestion contract
(level not an int in {0,1,2}, department not registered, tags not a list of
registered tags) is not a valid label, and the reference denies it.

    python3 -I paper/analysis/x6x_oracle.py --out results/<run>/oracle_domain.csv
"""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path

LEVELS = (0, 1, 2)  # O, S, C
LEVEL_SYMBOL = {0: "O", 1: "S", 2: "C"}
GENERAL = "GENERAL"
DEPARTMENTS = ("GENERAL", "FINANCE", "DEFENSE", "HEALTH", "INFRA")
SUBJECT_DEPARTMENTS = ("FINANCE", "DEFENSE", "HEALTH", "INFRA")
VOCABULARY = ("AUDIT_2026", "PROJ_ALPHA", "PROJ_BRAVO")
ALLOWED_NETWORKS = ("internal",)
POLICIES = ("strict", "relaxed")
ENVIRONMENTS = ("internal", "external")


def powerset(items):
    return [tuple(c) for r in range(len(items) + 1) for c in itertools.combinations(items, r)]


def _valid_level(value):
    return type(value) is int and value in LEVELS


def valid_chunk_label(chunk):
    """True iff the label satisfies the ingestion contract."""
    if not _valid_level(chunk.get("classification_level")):
        return False
    if chunk.get("classification") is not None and chunk["classification"] != LEVEL_SYMBOL[chunk["classification_level"]]:
        return False
    dept = chunk.get("department")
    if type(dept) is not str or dept not in DEPARTMENTS:
        return False
    tags = chunk.get("need_to_know")
    if type(tags) is not list or not all(type(t) is str and t in VOCABULARY for t in tags):
        return False
    return True


def allow(subject, chunk, policy, network):
    """Reference decision Pi(s, c, e); malformed labels are denied."""
    if policy not in POLICIES:
        raise ValueError("unknown policy %r" % (policy,))
    if network not in ALLOWED_NETWORKS:
        return False
    if not valid_chunk_label(chunk):
        return False
    s_level = subject["clearance_level"]
    s_depts = {subject["department"], GENERAL}
    s_tags = set(subject["need_to_know"])
    level_ok = chunk["classification_level"] <= s_level
    dept_ok = chunk["department"] in s_depts
    if policy == "relaxed":
        dept_ok = dept_ok or chunk["classification_level"] == 0
    tags_ok = set(chunk["need_to_know"]) <= s_tags
    return level_ok and dept_ok and tags_ok


def domain_subjects():
    out = []
    for level, dept, tags in itertools.product(LEVELS, SUBJECT_DEPARTMENTS, powerset(VOCABULARY)):
        sub = "s_%s_%s_%s" % (LEVEL_SYMBOL[level], dept, "+".join(tags) or "none")
        out.append({"sub": sub, "clearance": LEVEL_SYMBOL[level], "clearance_level": level,
                    "department": dept, "need_to_know": list(tags)})
    return out


def domain_chunks():
    out = []
    for level, dept, tags in itertools.product(LEVELS, DEPARTMENTS, powerset(VOCABULARY)):
        cid = "x6x_%s_%s_%s" % (LEVEL_SYMBOL[level], dept, "+".join(tags) or "none")
        out.append({"chunk_id": cid, "classification": LEVEL_SYMBOL[level], "classification_level": level,
                    "department": dept, "need_to_know": list(tags)})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    subjects, chunks = domain_subjects(), domain_chunks()
    assert len(subjects) == 96 and len(chunks) == 120
    args.out.parent.mkdir(parents=True, exist_ok=True)
    n = allowed = 0
    with args.out.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["subject", "chunk_id", "policy", "env", "oracle"])
        for s, c, p, e in itertools.product(subjects, chunks, POLICIES, ENVIRONMENTS):
            a = allow(s, c, p, e)
            w.writerow([s["sub"], c["chunk_id"], p, e, int(a)])
            n += 1
            allowed += a
    digest = hashlib.sha256(args.out.read_bytes()).hexdigest()
    print(json.dumps({"pairs": n, "allowed": allowed, "sha256": digest}))


if __name__ == "__main__":
    main()
