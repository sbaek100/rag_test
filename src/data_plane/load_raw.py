"""Load the local GovReport and WMDP Parquet datasets and report statistics."""

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATASET_GLOBS = ("govreport/*.parquet", "wmdp/*.parquet")
TEXT_COLUMN_PRIORITY = (
    "text",
    "report",
    "question",
    "content",
    "document",
    "body",
)


def discover_raw_files(raw_dir: Optional[Path] = None) -> List[Path]:
    """Return all expected raw Parquet files in deterministic path order."""
    base_dir = Path(raw_dir) if raw_dir is not None else DEFAULT_RAW_DIR
    files = []
    for pattern in DATASET_GLOBS:
        files.extend(base_dir.glob(pattern))
    return sorted(path for path in files if path.is_file())


def load_raw_datasets(raw_dir: Optional[Path] = None) -> Dict[str, pd.DataFrame]:
    """Load GovReport and WMDP Parquet files keyed by raw-relative path."""
    base_dir = Path(raw_dir) if raw_dir is not None else DEFAULT_RAW_DIR
    files = discover_raw_files(base_dir)
    if not files:
        patterns = ", ".join(DATASET_GLOBS)
        raise FileNotFoundError(
            "No raw Parquet files found below {} (expected: {})".format(
                base_dir, patterns
            )
        )

    datasets = {}
    for path in files:
        key = path.relative_to(base_dir).as_posix()
        datasets[key] = pd.read_parquet(path)
    return datasets


def select_text_column(frame: pd.DataFrame) -> str:
    """Choose the canonical source-text column used for length statistics."""
    for column in TEXT_COLUMN_PRIORITY:
        if column in frame.columns:
            return column

    string_columns = [
        str(column)
        for column in frame.columns
        if pd.api.types.is_string_dtype(frame[column].dtype)
        or frame[column].dtype == object
    ]
    if string_columns:
        return string_columns[0]
    raise ValueError("No text-like column found in columns: {}".format(list(frame.columns)))


def text_length_stats(frame: pd.DataFrame, text_column: str) -> Tuple[float, float, int]:
    """Return mean, median, and maximum character counts for one text column."""
    lengths = frame[text_column].fillna("").astype(str).str.len()
    if lengths.empty:
        return 0.0, 0.0, 0
    return float(lengths.mean()), float(lengths.median()), int(lengths.max())


def format_dataset_summary(name: str, frame: pd.DataFrame) -> str:
    """Format a human-readable row, schema, and text-length summary."""
    text_column = select_text_column(frame)
    mean_length, median_length, max_length = text_length_stats(frame, text_column)
    lines = [
        "[{}]".format(name),
        "  rows: {}".format(len(frame)),
        "  columns: {}".format(", ".join(str(column) for column in frame.columns)),
        "  text_column: {}".format(text_column),
        "  text_length_chars: mean={:.2f}, median={:.2f}, max={}".format(
            mean_length, median_length, max_length
        ),
    ]
    return "\n".join(lines)


def print_dataset_summaries(datasets: Dict[str, pd.DataFrame]) -> None:
    """Print one summary block per loaded Parquet file."""
    summaries = [
        format_dataset_summary(name, datasets[name]) for name in sorted(datasets)
    ]
    print("\n\n".join(summaries))


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point; an optional first argument overrides the raw data directory."""
    arguments = list(argv) if argv is not None else []
    raw_dir = Path(arguments[0]) if arguments else DEFAULT_RAW_DIR
    print_dataset_summaries(load_raw_datasets(raw_dir))
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))
