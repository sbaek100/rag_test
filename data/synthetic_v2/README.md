# Synthetic Mixed-Pattern Corpus v2

This corpus mixes document-level label patterns so document-level access
control retains a non-empty authorized pool for lower-clearance subjects.
The deterministic seed-42 mix is 40% `O`, 30% `O-S-O`, and 30% `O-S-C-O`.
Records follow `docs/contracts/chunk_metadata_schema.md` version 1.1.

Regenerate from the repository root:

```bash
nice -n 10 .venv/bin/python scripts/synthesize_mixed_docs.py \
  --seed 42 \
  --output-dir data/synthetic_v2 \
  --corpus-version synthetic-v2 \
  --pattern-ratios O=0.4,O-S-O=0.3,O-S-C-O=0.3
```

The v1 stress corpus in `data/synthetic/` remains unchanged.
