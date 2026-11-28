#!/usr/bin/env python3
"""Fault injection for the policy-to-filter compiler (C-43).

The manuscript claims that comparing the policy decision with the compiled
search filter over the whole corpus catches a faulty translation. This script
tests that claim: it builds deliberately wrong filters for five translation
rules, then runs the same whole-corpus comparison and reports what it catches.

The shipped compiler is not modified. Each fault is produced by assembling a
wrong AST from the same policy constraints, which is what a compiler bug would
emit. Detection means the admitted set differs from the reference policy on at
least one (subject, chunk) pair.

    .venv/bin/python paper/analysis/fault_injection.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.control_plane.pdp import (load_policy_config, reference_allow_chunk,  # noqa: E402
                                   reference_decision)
from src.control_plane.filter_compiler import (and_, or_, compile_constraints,  # noqa: E402
                                               evaluate_ast, FilterCompileError)
from src.control_plane.filter_backend.qdrant import QdrantFilterBackend  # noqa: E402

FIELD_LEVEL, FIELD_DEPT, FIELD_NTK = "classification_level", "department", "need_to_know"


def leaf(field, op, value):
    return {"field": field, "op": op, "value": value}


def policy(mode):
    cfg = load_policy_config()
    if mode == "relaxed":
        cfg = dict(cfg, cross_department_read_up=True, cross_department_max_level=0)
    return cfg


# --------------------------------------------------------------------------- #
# Faults: each returns the AST a buggy compiler would produce.
# --------------------------------------------------------------------------- #
def correct(c, cfg):
    return compile_constraints(c, cfg)


def _swap_top_level(node, new):
    """Replace only the subject clearance bound, not the relaxed open-chunk leaf."""
    if "and" not in node:
        return node
    out = []
    for n in node["and"]:
        if (n.get("field") == FIELD_LEVEL and n.get("op") == "lte"
                and n.get("value") == new["_orig"]):
            out.append({k: v for k, v in new.items() if k != "_orig"})
        else:
            out.append(n)
    return {"and": out}


def fault_level_lowered(c, cfg):
    """Clearance bound lowered by one level."""
    return _swap_top_level(compile_constraints(c, cfg),
                           {"field": FIELD_LEVEL, "op": "lte",
                            "value": c.max_classification_level - 1,
                            "_orig": c.max_classification_level})


def fault_unsupported_operator(c, cfg):
    """Clearance bound emitted with an operator outside the compiler vocabulary."""
    return _swap_top_level(compile_constraints(c, cfg),
                           {"field": FIELD_LEVEL, "op": "lt",
                            "value": c.max_classification_level,
                            "_orig": c.max_classification_level})


def fault_level_raised(c, cfg):
    """Clearance bound raised by one level."""
    return _swap_top_level(compile_constraints(c, cfg),
                           {"field": FIELD_LEVEL, "op": "lte",
                            "value": c.max_classification_level + 1,
                            "_orig": c.max_classification_level})


def fault_department_dropped(c, cfg):
    """Department condition omitted from the conjunction."""
    return _drop(compile_constraints(c, cfg), FIELD_DEPT)


def fault_tags_dropped(c, cfg):
    """Need-to-know subset check omitted (tags treated as unconstrained)."""
    return _drop(compile_constraints(c, cfg), FIELD_NTK)


def fault_relaxed_parentheses(c, cfg):
    """Relaxed rule bound at the top level, so the open-chunk exception also
    escapes the tag condition."""
    lvl = leaf(FIELD_LEVEL, "lte", c.max_classification_level)
    dept = leaf(FIELD_DEPT, "in", sorted(set(c.departments)))
    ntk = leaf(FIELD_NTK, "subset_of", sorted(set(c.need_to_know)))
    cross = leaf(FIELD_LEVEL, "lte", int(cfg.get("cross_department_max_level", 0)))
    if not c.cross_department_read_up:
        return and_(lvl, dept, ntk)
    return or_(and_(lvl, dept, ntk), cross)      # correct: AND(lvl, ntk, OR(dept, cross))


def _swap_level(node, new):
    if "and" in node or "or" in node:
        key = "and" if "and" in node else "or"
        return {key: [_swap_level(n, new) for n in node[key]]}
    if node.get("field") == FIELD_LEVEL and node.get("op") == "lte":
        return dict(new)
    return node


def _drop(node, field):
    if "and" in node or "or" in node:
        key = "and" if "and" in node else "or"
        kept = [_drop(n, field) for n in node[key]]
        kept = [n for n in kept if n is not None]
        if not kept:
            return None
        return {key: kept} if len(kept) > 1 else kept[0]
    return None if node.get("field") == field else node


FAULTS = [
    ("등급 상한을 한 단계 높게 컴파일", "Clearance bound raised by one level", fault_level_raised),
    ("등급 상한을 한 단계 낮게 컴파일", "Clearance bound lowered by one level", fault_level_lowered),
    ("허용 부서 조건 누락", "Department condition omitted", fault_department_dropped),
    ("업무상 필요 권한 조건 누락", "Need-to-know condition omitted", fault_tags_dropped),
    ("완화 정책의 결합 범위 오류", "Relaxed rule bound at the wrong level", fault_relaxed_parentheses),
    ("어휘 밖 연산자로 컴파일", "Operator outside the compiler vocabulary", fault_unsupported_operator),
]


def main():
    chunks = [json.loads(l) for l in (ROOT / "data/synthetic_v2/chunks.jsonl").open()]
    subjects = json.loads((ROOT / "data/synthetic_v2/subjects.json").read_text())
    if isinstance(subjects, dict):
        subjects = list(subjects.values())

    rows = []
    for ko, en, fn in [("정상 컴파일", "Correct compilation", correct)] + FAULTS:
        over = under = 0            # over-admission (security) / over-blocking (utility)
        combos = 0
        rejected = False
        by_policy = {}
        for mode in ("strict", "relaxed"):
            cfg = policy(mode)
            m_over = m_under = 0
            for s in subjects:
                env = s["env"]
                sub = {k: v for k, v in s.items() if k != "env"}
                dec = reference_decision(sub, env, config=cfg)
                if not dec.allow:
                    continue
                combos += 1
                ast = fn(dec.constraints, cfg)
                try:
                    if ast is not None:
                        evaluate_ast(ast, chunks[0])
                except FilterCompileError:
                    rejected = True
                    continue
                for c in chunks:
                    allowed_ref = reference_allow_chunk(sub, env, c, config=cfg)
                    allowed_ast = evaluate_ast(ast, c) if ast is not None else True
                    if allowed_ast and not allowed_ref:
                        m_over += 1
                    elif allowed_ref and not allowed_ast:
                        m_under += 1
            by_policy[mode] = dict(over_admitted=m_over, over_blocked=m_under)
            over += m_over
            under += m_under
        rows.append(dict(ko=ko, en=en, combinations=combos, rejected_by_validation=rejected,
                         by_policy=by_policy,
                         pairs_compared=0 if rejected else combos * len(chunks),
                         over_admitted=over, over_blocked=under,
                         detected=bool(over or under or rejected)))

    # The undetected fault is equivalent to the correct filter *on this corpus*.
    # Adding one chunk that distinguishes the two formulas makes it observable.
    # The tag must belong to the finite vocabulary, or indexing would reject the
    # chunk before it could ever be searched (src/data_plane/index_qdrant.py).
    probe = {"chunk_id": "probe_open_tagged", "classification": "O",
             "classification_level": 0, "department": "DEFENSE",
             "need_to_know": ["PROJ_BRAVO"]}
    bad = QdrantFilterBackend.from_policy_config(policy("strict")).check_vocabulary([probe])
    if bad:
        raise SystemExit("probe chunk outside the policy vocabulary: %r" % bad)
    over = under = 0
    for mode in ("strict", "relaxed"):
        cfg = policy(mode)
        for sj in subjects:
            env = sj["env"]
            sub = {k: v for k, v in sj.items() if k != "env"}
            dec = reference_decision(sub, env, config=cfg)
            if not dec.allow:
                continue
            ast = fault_relaxed_parentheses(dec.constraints, cfg)
            ref = reference_allow_chunk(sub, env, probe, config=cfg)
            got = evaluate_ast(ast, probe)
            over += got and not ref
            under += ref and not got
    rows.append(dict(ko="완화 정책의 결합 범위 오류 (구별 청크 추가)",
                     en="Relaxed rule bound at the wrong level, with a distinguishing chunk",
                     combinations=len(subjects) * 2, rejected_by_validation=False,
                     pairs_compared=len(subjects) * 2, over_admitted=int(over),
                     over_blocked=int(under), detected=bool(over or under)))

    out = ROOT / "paper/tables/fault_injection.json"
    out.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n")
    n_pairs = len(chunks) * len(subjects) * 2
    print("주체 %d명 × 청크 %d개 × 정책 2종 = %d쌍\n" % (len(subjects), len(chunks), n_pairs))
    print("%-34s %10s %10s %6s" % ("변환 오류", "과잉 허용", "과잉 차단", "검출"))
    for r in rows:
        mark = "연산자 거부" if r["rejected_by_validation"] else ("O" if r["detected"] else "X")
        bp = r.get("by_policy") or {}
        split = "  ".join("%s %d/%d" % (m, v["over_admitted"], v["over_blocked"])
                          for m, v in bp.items())
        print("%-34s %10d %10d %8s   %s" % (r["ko"], r["over_admitted"], r["over_blocked"], mark, split))
    print("\n검출률 %d/%d" % (sum(r["detected"] for r in rows[1:]), len(rows) - 1))
    print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
