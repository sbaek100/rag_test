# N2SF fine-grained access policy (owner: claude, task C-10)
#
# Contract: docs/contracts/policy_eval_contract.md (PDP input/output)
# Formal model: paper/01_problem_definition.md  Def. 2 (Pi_N2SF), Def. 3 (A(s,e))
#
# Two entry points:
#   data.n2sf.decision     -- per-(subject, env) decision + constraints for the
#                             Vector Hard-Filter compiler (one call per query).
#   data.n2sf.allow_chunk  -- per-(subject, env, chunk) predicate. Used ONLY for
#                             differential testing of filter faithfulness
#                             (Theorem 1 assumption (ii)); never on the hot path.
#
# Lattice: O(0) < S(1) < C(2). Compartments: department (exact membership) and
# need_to_know tags (chunk tags must be a subset of subject tags).
# Cross-department read-up is DISABLED by default (data.config.cross_department_read_up=false):
# a C-cleared subject of dept A does NOT see S chunks of dept B. See policy/README.md §3.

package n2sf

import rego.v1

policy_version := "n2sf-1.0"

default allow := false

# ---------------------------------------------------------------------------
# Configuration (data.config, see policy/data.json) with safe defaults
# ---------------------------------------------------------------------------

levels := {"O": 0, "S": 1, "C": 2}

general_department := data.config.general_department

allowed_networks := data.config.allowed_networks

cross_department_read_up := data.config.cross_department_read_up

# ---------------------------------------------------------------------------
# Subject normalization
# ---------------------------------------------------------------------------

# Prefer the numeric claim; fall back to the symbolic one. If both are present
# they must agree, otherwise the subject is malformed and nothing is allowed.
# object.get(..., null) makes "claim absent" an explicit value instead of an
# undefined reference, which `not` cannot negate reliably inside builtins.
clearance_level_claim := object.get(input.subject, "clearance_level", null)

clearance_symbol_claim := object.get(input.subject, "clearance", null)

subject_level := n if {
	n := clearance_level_claim
	is_number(n)
	n in {0, 1, 2}
	not level_claims_conflict
}

subject_level := levels[clearance_symbol_claim] if {
	clearance_level_claim == null
	clearance_symbol_claim in object.keys(levels)
}

level_claims_conflict if {
	is_number(clearance_level_claim)
	clearance_symbol_claim in object.keys(levels)
	levels[clearance_symbol_claim] != clearance_level_claim
}

# Departments: `department` (string) and/or `departments` (array); GENERAL always added.
subject_departments := union_set if {
	single := {d | d := input.subject.department; is_string(d)}
	multi := {d | some d in input.subject.departments; is_string(d)}
	union_set := ((single | multi) | {general_department})
}

subject_tags := {t | some t in input.subject.need_to_know; is_string(t)}

# ---------------------------------------------------------------------------
# Environment constraints  (psi(e) in Def. 2)
# ---------------------------------------------------------------------------

env_ok if {
	input.env.network in allowed_networks
}

# ---------------------------------------------------------------------------
# Subject-level decision
# ---------------------------------------------------------------------------

allow if {
	input.action == "retrieve"
	env_ok
	subject_level >= 0
	count(subject_departments) > 0
}

# Reasons are returned for denied requests so the caller can log them.
deny_reasons contains "action_not_retrieve" if input.action != "retrieve"

deny_reasons contains "env_network_not_allowed" if not env_ok

deny_reasons contains "clearance_missing_or_conflicting" if not subject_level

# Constraints consumed by the filter compiler. Semantics:
#   classification_level <= max_classification_level
#   department in departments
#   need_to_know subset_of need_to_know   (empty chunk tag list always passes)
#   if cross_department_read_up: chunks of other departments are allowed only
#   up to cross_department_max_level (see README §3) -- default disabled.
constraints := c if {
	allow
	c := {
		"max_classification_level": subject_level,
		"departments": sort(subject_departments),
		"need_to_know": sort(subject_tags),
		"cross_department_read_up": cross_department_read_up,
	}
}

decision := {
	"allow": allow,
	"constraints": constraints,
	"deny_reasons": sort(deny_reasons),
	"policy_version": policy_version,
} if {
	allow
}

decision := {
	"allow": false,
	"constraints": null,
	"deny_reasons": sort(deny_reasons),
	"policy_version": policy_version,
} if {
	not allow
}

# ---------------------------------------------------------------------------
# Per-chunk predicate  (Pi_N2SF(s, c, e), Def. 2) -- for differential tests
# ---------------------------------------------------------------------------

default allow_chunk := false

allow_chunk if {
	allow
	chunk := input.chunk
	chunk.classification_level <= subject_level
	chunk.department in subject_departments
	every t in chunk.need_to_know {
		t in subject_tags
	}
}

# Optional relaxed mode: read-up across departments for low-level chunks only.
allow_chunk if {
	allow
	cross_department_read_up == true
	chunk := input.chunk
	not chunk.department in subject_departments
	chunk.classification_level <= data.config.cross_department_max_level
	chunk.classification_level <= subject_level
	every t in chunk.need_to_know {
		t in subject_tags
	}
}
