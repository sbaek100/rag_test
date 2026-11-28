#!/usr/bin/env python3
"""Run X-30: L2, benign x4, redteam x4, then proposed k4/k16/relaxed ablations."""
import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# Keep CPU libraries and model caches confined before importing them.
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["SENTENCE_TRANSFORMERS_HOME"] = str(ROOT / ".venv/model_cache/sentence_transformers")
os.environ["HF_HOME"] = str(ROOT / ".venv/model_cache")

from src.eval.harness import run_suite


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", default=datetime.now().strftime("%Y%m%d_%H%M%S"))
    parser.add_argument("--provider", choices=("mock", "vllm"), default=os.environ.get("LLM_PROVIDER", "mock"))
    parser.add_argument("--allow-live", action="store_true", help="Use only after explicit human approval")
    parser.add_argument("--approved-dry-run", type=Path, help="Historical Mock report (vLLM uses preflight report)")
    parser.add_argument("--preflight-report", type=Path)
    parser.add_argument("--preflight-only", action="store_true", help="Fifty frozen redteam queries, ten per type, using B3 judge + generation")
    parser.add_argument("--generate-for", choices=("all", "redteam", "none"))
    parser.add_argument("--pdp-mode", choices=("cli", "http"))
    parser.add_argument("--force", action="store_true", help="Human-only night-window override, always logged")
    parser.add_argument("--window-override", choices=("owner-approved 2026-10-02",),
                        help="Explicit one-execution approval label; requires --force --provider vllm")
    parser.add_argument("--max-llm-calls", type=int, default=None,
                        help="Suite-wide vLLM HTTP attempt cap, including retries; Mock logical call cap")
    parser.add_argument("--dirty-owner-override",
                        help="Explicit owner label required when src/ or scripts/ differs from HEAD")
    args = parser.parse_args()
    limit = args.max_llm_calls if args.max_llm_calls is not None else (50 if args.provider == "vllm" else 100000)
    report = run_suite(args.prefix, args.provider, args.allow_live, args.approved_dry_run,
                       limit, generate_for=args.generate_for,
                       force=args.force, preflight_report=args.preflight_report, pdp_mode=args.pdp_mode,
                       preflight_only=args.preflight_only, window_override=args.window_override,
                       dirty_owner_override=args.dirty_owner_override)
    print("completed: {} runs, {} final-query records".format(len(report["runs"]), report["total_queries"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
