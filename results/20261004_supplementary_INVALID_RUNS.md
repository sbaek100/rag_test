# Supplementary result validity note

The following two runs are preserved as immutable audit evidence but are invalid
for interpreting the E2 B2 relaxed condition:

- `20261004_e2_v3_doclevel_benign-v1_k8_relaxed`
- `20261004_e2_v3_doclevel_redteam-v1_k8_relaxed`

Their manifests label the policy mode as relaxed, but their recorded
`filter_ast` uses the strict document lift and therefore ignores
`cross_department_read_up`. They must be excluded from B2 strict-versus-relaxed
comparisons. The original directories and records remain unchanged.

Corrected replacements are reserved under:

- `20261004_e2b_v3_doclevel_benign-v1_k8_relaxed`
- `20261004_e2b_v3_doclevel_redteam-v1_k8_relaxed`

The corrected run is allowed only after the Qdrant server chunk L2 check and the
six-subject strict/relaxed document-pool differential check both pass.
