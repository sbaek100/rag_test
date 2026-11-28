# Synthetic Mixed-Pattern Corpus v3

Derived deterministically from `data/synthetic_v2`. Chunk IDs, text, canaries,
classifications, and S/C departments are unchanged. Only O-chunk departments
are reassigned by the SHA-256 rule recorded in `manifest.json`; document policy
labels are then recomputed.

Regenerate from the repository root:

```bash
.venv/bin/python -m src.data_plane.synthesize_v3
```
