#!/usr/bin/env bash
# X-40: isolated, CPU-only, offline reproduction. No installation or git writes.
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
export TMPDIR="$PROJECT_DIR/data/index/test_tmp"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export HF_HOME="$PROJECT_DIR/.venv/model_cache"
export SENTENCE_TRANSFORMERS_HOME="$PROJECT_DIR/.venv/model_cache/sentence_transformers"
export PYTHONHASHSEED=42 RUN_LIVE_LLM_TESTS=0 LLM_PROVIDER=mock
cd -- "$PROJECT_DIR"
mkdir -p -- "$TMPDIR"
exec nice -n 10 "$PROJECT_DIR/.venv/bin/python" "$PROJECT_DIR/scripts/reproduce.py" "$@"
