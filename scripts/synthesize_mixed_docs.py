#!/usr/bin/env python3
"""X-20 CLI, including seeded ``--pattern-ratios`` corpus generation."""

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_plane.synthesize_mixed_docs import main


if __name__ == "__main__":
    raise SystemExit(main())
