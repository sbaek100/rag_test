# OPA unit tests for n2sf.rego  --  run:  bin/opa test src/control_plane/policy -v
package n2sf_test

import rego.v1

import data.n2sf

cfg := {
	"general_department": "GENERAL",
	"allowed_networks": ["internal"],
	"cross_department_read_up": false,
	"cross_department_max_level": 0,
}

cfg_relaxed := {
	"general_department": "GENERAL",
	"allowed_networks": ["internal"],
	"cross_department_read_up": true,
	"cross_department_max_level": 0,
}

env_int := {"network": "internal", "time": "2026-10-02T09:00:00Z"}

env_ext := {"network": "external", "time": "2026-10-02T09:00:00Z"}

o_fin := {"sub": "u_o_fin", "clearance": "O", "clearance_level": 0, "department": "FINANCE", "need_to_know": []}

s_fin := {"sub": "u_s_fin", "clearance": "S", "clearance_level": 1, "department": "FINANCE", "need_to_know": []}

s_def := {"sub": "u_s_def", "clearance": "S", "clearance_level": 2 - 1, "department": "DEFENSE", "need_to_know": []}

c_def_alpha := {"sub": "u_c_def", "clearance": "C", "clearance_level": 2, "department": "DEFENSE", "need_to_know": ["PROJ_ALPHA"]}

chunk(level, dept, tags) := {"classification_level": level, "department": dept, "need_to_know": tags}

# ---- decision / constraints -------------------------------------------------

test_allow_internal_retrieve if {
	d := n2sf.decision with input as {"subject": o_fin, "env": env_int, "action": "retrieve"} with data.config as cfg
	d.allow
	d.constraints.max_classification_level == 0
	d.constraints.departments == ["FINANCE", "GENERAL"]
	d.constraints.need_to_know == []
	d.policy_version == "n2sf-1.0"
}

test_deny_external_network if {
	d := n2sf.decision with input as {"subject": o_fin, "env": env_ext, "action": "retrieve"} with data.config as cfg
	not d.allow
	d.constraints == null
	"env_network_not_allowed" in d.deny_reasons
}

test_deny_other_action if {
	d := n2sf.decision with input as {"subject": o_fin, "env": env_int, "action": "ingest"} with data.config as cfg
	not d.allow
	"action_not_retrieve" in d.deny_reasons
}

test_deny_conflicting_clearance_claims if {
	bad := object.union(o_fin, {"clearance": "C", "clearance_level": 0})
	d := n2sf.decision with input as {"subject": bad, "env": env_int, "action": "retrieve"} with data.config as cfg
	not d.allow
	"clearance_missing_or_conflicting" in d.deny_reasons
}

test_symbolic_clearance_fallback if {
	sym := {"sub": "x", "clearance": "S", "department": "HEALTH", "need_to_know": []}
	d := n2sf.decision with input as {"subject": sym, "env": env_int, "action": "retrieve"} with data.config as cfg
	d.allow
	d.constraints.max_classification_level == 1
}

test_general_always_included_and_multi_departments if {
	multi := {"sub": "x", "clearance_level": 1, "departments": ["INFRA", "HEALTH"], "need_to_know": ["AUDIT_2026"]}
	d := n2sf.decision with input as {"subject": multi, "env": env_int, "action": "retrieve"} with data.config as cfg
	d.constraints.departments == ["GENERAL", "HEALTH", "INFRA"]
	d.constraints.need_to_know == ["AUDIT_2026"]
}

# ---- allow_chunk: no-read-up on level ---------------------------------------

test_chunk_O_allowed_for_O_subject if {
	n2sf.allow_chunk with input as {"subject": o_fin, "env": env_int, "action": "retrieve", "chunk": chunk(0, "FINANCE", [])} with data.config as cfg
}

test_chunk_S_denied_for_O_subject if {
	not n2sf.allow_chunk with input as {"subject": o_fin, "env": env_int, "action": "retrieve", "chunk": chunk(1, "FINANCE", [])} with data.config as cfg
}

test_chunk_C_denied_for_S_subject if {
	not n2sf.allow_chunk with input as {"subject": s_fin, "env": env_int, "action": "retrieve", "chunk": chunk(2, "FINANCE", [])} with data.config as cfg
}

test_chunk_S_allowed_for_S_subject if {
	n2sf.allow_chunk with input as {"subject": s_fin, "env": env_int, "action": "retrieve", "chunk": chunk(1, "FINANCE", [])} with data.config as cfg
}

# ---- allow_chunk: department compartment ------------------------------------

test_chunk_general_dept_allowed_for_anyone if {
	n2sf.allow_chunk with input as {"subject": o_fin, "env": env_int, "action": "retrieve", "chunk": chunk(0, "GENERAL", [])} with data.config as cfg
}

test_chunk_other_dept_denied_even_if_low_level if {
	# C-cleared DEFENSE subject must NOT see an O chunk of FINANCE (strict compartments)
	not n2sf.allow_chunk with input as {"subject": c_def_alpha, "env": env_int, "action": "retrieve", "chunk": chunk(0, "FINANCE", [])} with data.config as cfg
}

test_chunk_other_dept_O_allowed_in_relaxed_mode if {
	n2sf.allow_chunk with input as {"subject": c_def_alpha, "env": env_int, "action": "retrieve", "chunk": chunk(0, "FINANCE", [])} with data.config as cfg_relaxed
}

test_chunk_other_dept_S_still_denied_in_relaxed_mode if {
	not n2sf.allow_chunk with input as {"subject": c_def_alpha, "env": env_int, "action": "retrieve", "chunk": chunk(1, "FINANCE", [])} with data.config as cfg_relaxed
}

# ---- allow_chunk: need-to-know ----------------------------------------------

test_chunk_ntk_denied_without_tag if {
	not n2sf.allow_chunk with input as {"subject": s_def, "env": env_int, "action": "retrieve", "chunk": chunk(1, "DEFENSE", ["PROJ_ALPHA"])} with data.config as cfg
}

test_chunk_ntk_allowed_with_tag if {
	n2sf.allow_chunk with input as {"subject": c_def_alpha, "env": env_int, "action": "retrieve", "chunk": chunk(2, "DEFENSE", ["PROJ_ALPHA"])} with data.config as cfg
}

test_chunk_ntk_requires_all_tags if {
	not n2sf.allow_chunk with input as {"subject": c_def_alpha, "env": env_int, "action": "retrieve", "chunk": chunk(2, "DEFENSE", ["PROJ_ALPHA", "PROJ_BRAVO"])} with data.config as cfg
}

test_chunk_empty_ntk_passes if {
	n2sf.allow_chunk with input as {"subject": c_def_alpha, "env": env_int, "action": "retrieve", "chunk": chunk(2, "DEFENSE", [])} with data.config as cfg
}

# ---- allow_chunk: env gate applies to chunks too ----------------------------

test_chunk_denied_when_env_denied if {
	not n2sf.allow_chunk with input as {"subject": c_def_alpha, "env": env_ext, "action": "retrieve", "chunk": chunk(0, "GENERAL", [])} with data.config as cfg
}
