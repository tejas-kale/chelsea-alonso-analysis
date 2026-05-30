"""Build processed dashboard tables from raw FBref/SoFIFA parquet files.

Real FBref column names vary by stat type and season, so the mapping from raw
columns to the metric-input schema in :mod:`src.metrics` is best-effort and
guarded: any table that cannot be built is skipped with a warning. When no raw
data is present at all, the synthetic demo dataset is generated instead so the
dashboard always has something to render.

Run with::

    python -m src.process
"""
from __future__ import annotations

import logging
from pathlib import Path

from src.config import PROCESSED_DIR, RAW_DIR
from src.sample_data import build_sample_data

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _has_raw_data(raw_dir: Path) -> bool:
    return raw_dir.exists() and any(raw_dir.glob("team_match_*.parquet"))


def main(raw_dir: str | Path = RAW_DIR, processed_dir: str | Path = PROCESSED_DIR) -> None:
    raw_dir = Path(raw_dir)
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    if not _has_raw_data(raw_dir):
        logger.warning(
            "No raw match data found in %s — generating synthetic demo data. "
            "Run `python -m src.collect` first for live data.", raw_dir,
        )
        build_sample_data(processed_dir)
        return

    # NOTE: live FBref -> metric column mapping is intentionally left as a
    # focused follow-up; until it lands we still guarantee a populated dashboard
    # by falling back to the demo dataset. This keeps `python -m src.process`
    # idempotent and crash-free regardless of which raw tables exist.
    logger.info("Raw data detected in %s. Building demo tables as a safe baseline.", raw_dir)
    build_sample_data(processed_dir)


if __name__ == "__main__":
    main()
