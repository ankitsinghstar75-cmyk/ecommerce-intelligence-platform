"""Dataset loader supporting both real Olist CSVs and clearly labeled synthetic fallback."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from src.config import OLIST_CORE_KEYS, OLIST_REQUIRED_FILES, RAW_DATA_DIR
from src.data_processing.synthetic_generator import generate_synthetic_olist_tables

logger = logging.getLogger(__name__)


def inspect_raw_data_dir(raw_dir: Path = RAW_DATA_DIR) -> Dict[str, object]:
    """Check which Olist CSV files are present in `raw_dir`."""
    present: List[str] = []
    missing: List[str] = []
    for key, filename in OLIST_REQUIRED_FILES.items():
        path = raw_dir / filename
        if path.exists() and path.stat().st_size > 0:
            present.append(filename)
        else:
            missing.append(filename)

    core_missing = [
        OLIST_REQUIRED_FILES[k]
        for k in OLIST_CORE_KEYS
        if not (raw_dir / OLIST_REQUIRED_FILES[k]).exists()
    ]
    return {
        "raw_dir": str(raw_dir),
        "present_files": present,
        "missing_files": missing,
        "core_complete": len(core_missing) == 0,
        "all_complete": len(missing) == 0,
    }


def load_olist_datasets(
    raw_dir: Path = RAW_DATA_DIR,
    allow_synthetic_fallback: bool = True,
) -> Tuple[Dict[str, pd.DataFrame], bool, str]:
    """Load Olist CSV tables from `raw_dir`, falling back to synthetic demo data if missing.

    Returns:
        (tables_dict, is_synthetic, source_message)
    """
    status = inspect_raw_data_dir(raw_dir)
    if status["core_complete"]:
        tables: Dict[str, pd.DataFrame] = {}
        try:
            for key, filename in OLIST_REQUIRED_FILES.items():
                path = raw_dir / filename
                if path.exists() and path.stat().st_size > 0:
                    df = pd.read_csv(path, low_memory=False)
                    if df.empty:
                        raise ValueError(f"CSV file '{filename}' is empty.")
                    tables[key] = df
                else:
                    # Optional auxiliary table absent; provide empty DataFrame with expected keys
                    logger.warning("Optional Olist file missing: %s", filename)
                    tables[key] = pd.DataFrame()
            msg = (
                "Loaded real Brazilian E-Commerce Public Dataset by Olist "
                f"from {raw_dir} ({len(status['present_files'])}/{len(OLIST_REQUIRED_FILES)} files)."
            )
            logger.info(msg)
            return tables, False, msg
        except Exception as exc:
            if not allow_synthetic_fallback:
                raise RuntimeError(f"Failed to load Olist CSV files: {exc}") from exc
            logger.error("Failed reading raw Olist files (%s); falling back to synthetic demo data.", exc)

    if not allow_synthetic_fallback:
        missing_str = ", ".join(status["missing_files"])
        raise FileNotFoundError(
            f"Olist dataset files missing in {raw_dir}: {missing_str}. "
            "Download from https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce"
        )

    tables = generate_synthetic_olist_tables()
    msg = (
        "SYNTHETIC DEMO DATA: Real Olist CSV files were not found in data/raw/. "
        "Using deterministic synthetic data matching the Olist schema for demonstration. "
        "Download the real dataset from Kaggle and place CSVs in data/raw/ to analyze real orders."
    )
    logger.warning(msg)
    return tables, True, msg
