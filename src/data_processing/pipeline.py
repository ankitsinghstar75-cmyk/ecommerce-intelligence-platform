"""End-to-end orchestration pipeline: load -> clean -> feature engineer -> save CSV & SQLite."""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from src.analytics.sql_engine import build_sqlite_database
from src.config import (
    CLEAN_ITEMS_PATH,
    CLEAN_ORDERS_PATH,
    CUSTOMERS_RFM_PATH,
    DATA_QUALITY_REPORT_PATH,
    METADATA_PATH,
    OLIST_REQUIRED_FILES,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    RAW_DATA_DIR,
    SQLITE_DB_PATH,
    ensure_directories,
)
from src.data_processing.cleaner import build_master_tables, clean_tables
from src.data_processing.loader import load_olist_datasets

logger = logging.getLogger(__name__)

# Bump when cleaning or feature-engineering logic changes to invalidate cached outputs
PIPELINE_VERSION = "1.1.0"


def compute_raw_fingerprint(raw_dir: Path = RAW_DATA_DIR) -> str:
    """Compute a fast fingerprint of raw dataset files (name, size, mtime) and pipeline version."""
    hasher = hashlib.sha256()
    hasher.update(f"pipeline_v={PIPELINE_VERSION}".encode("utf-8"))
    for key in sorted(OLIST_REQUIRED_FILES):
        filename = OLIST_REQUIRED_FILES[key]
        path = raw_dir / filename
        if path.exists():
            stat = path.stat()
            hasher.update(f"|{filename}:{stat.st_size}:{stat.st_mtime_ns}".encode("utf-8"))
        else:
            hasher.update(f"|{filename}:MISSING".encode("utf-8"))
    return hasher.hexdigest()


def _processed_paths(processed_dir: Path, db_path: Path | None = None) -> Dict[str, Path]:
    return {
        "orders": processed_dir / CLEAN_ORDERS_PATH.name,
        "items": processed_dir / CLEAN_ITEMS_PATH.name,
        "rfm": processed_dir / CUSTOMERS_RFM_PATH.name,
        "report": processed_dir / DATA_QUALITY_REPORT_PATH.name,
        "meta": processed_dir / METADATA_PATH.name,
        "db": db_path if db_path is not None else (processed_dir / SQLITE_DB_PATH.name),
    }


def is_pipeline_up_to_date(
    raw_dir: Path = RAW_DATA_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
    db_path: Path | None = None,
) -> bool:
    """Return True if processed CSVs, SQLite DB, and metadata match current raw inputs."""
    paths = _processed_paths(processed_dir, db_path)
    required = (paths["orders"], paths["items"], paths["rfm"], paths["meta"], paths["db"])
    if not all(p.exists() and p.stat().st_size > 0 for p in required):
        return False
    try:
        with open(paths["meta"], "r", encoding="utf-8") as f:
            meta = json.load(f)
    except Exception:
        return False
    expected_fp = compute_raw_fingerprint(raw_dir)
    return (
        meta.get("pipeline_version") == PIPELINE_VERSION
        and meta.get("raw_fingerprint") == expected_fp
    )


def run_data_pipeline(
    raw_dir: Path = RAW_DATA_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
    db_path: Path | None = None,
    allow_synthetic_fallback: bool = True,
    force_rebuild: bool = False,
) -> Dict[str, Any]:
    """Execute the ETL pipeline and persist cleaned artifacts & SQLite database.

    Skips redundant recomputation when processed artifacts already exist and the
    raw-data fingerprint + pipeline version are unchanged, unless `force_rebuild=True`.
    """
    ensure_directories()
    processed_dir.mkdir(parents=True, exist_ok=True)
    paths = _processed_paths(processed_dir, db_path)

    if not force_rebuild and is_pipeline_up_to_date(raw_dir=raw_dir, processed_dir=processed_dir, db_path=paths["db"]):
        logger.info("Inputs unchanged; reusing cached processed artifacts from %s.", processed_dir)
        cached = load_processed_artifacts(
            processed_dir=processed_dir,
            db_path=paths["db"],
            auto_run_if_missing=False,
        )
        cached["metadata"]["reused_cache"] = True
        return cached

    raw_fingerprint = compute_raw_fingerprint(raw_dir)
    raw_tables, is_synthetic, source_message = load_olist_datasets(
        raw_dir=raw_dir,
        allow_synthetic_fallback=allow_synthetic_fallback,
    )
    cleaned_tables, quality_report = clean_tables(raw_tables)
    orders_master, order_items_enriched, customers_rfm = build_master_tables(cleaned_tables)

    # Save processed CSV outputs
    orders_master.to_csv(paths["orders"], index=False)
    order_items_enriched.to_csv(paths["items"], index=False)
    customers_rfm.to_csv(paths["rfm"], index=False)

    # Build normalized + analytical SQLite database
    build_sqlite_database(
        cleaned_tables=cleaned_tables,
        orders_master=orders_master,
        order_items_enriched=order_items_enriched,
        customers_rfm=customers_rfm,
        db_path=paths["db"],
    )

    valid_orders = orders_master[orders_master["is_valid_sale"]]
    metadata: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "pipeline_version": PIPELINE_VERSION,
        "raw_fingerprint": raw_fingerprint,
        "reused_cache": False,
        "is_synthetic": is_synthetic,
        "source_label": "SYNTHETIC DEMO DATA" if is_synthetic else "Real Olist Dataset (Kaggle)",
        "source_message": source_message,
        "total_orders": int(len(orders_master)),
        "valid_orders": int(len(valid_orders)),
        "unique_customers": int(orders_master["customer_unique_id"].nunique()),
        "total_revenue": round(float(valid_orders["order_revenue"].sum()), 2),
        "avg_order_value": round(float(valid_orders["order_revenue"].mean()), 2) if not valid_orders.empty else 0.0,
        "date_min": str(orders_master["order_purchase_timestamp"].min().date()),
        "date_max": str(orders_master["order_purchase_timestamp"].max().date()),
        "db_path": (
            str(paths["db"].relative_to(PROJECT_ROOT)).replace("\\", "/")
            if paths["db"].is_relative_to(PROJECT_ROOT)
            else str(paths["db"])
        ),
    }

    with open(paths["report"], "w", encoding="utf-8") as f:
        json.dump(quality_report, f, indent=2)
    with open(paths["meta"], "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    logger.info(
        "Pipeline complete (%s): %d orders, %d items, %d customers.",
        metadata["source_label"],
        metadata["total_orders"],
        len(order_items_enriched),
        metadata["unique_customers"],
    )
    return {
        "metadata": metadata,
        "quality_report": quality_report,
        "orders_master": orders_master,
        "order_items_enriched": order_items_enriched,
        "customers_rfm": customers_rfm,
    }


def load_processed_artifacts(
    processed_dir: Path = PROCESSED_DATA_DIR,
    db_path: Path | None = None,
    auto_run_if_missing: bool = True,
) -> Dict[str, Any]:
    """Load pre-processed CSVs and metadata, running the pipeline if missing."""
    paths = _processed_paths(processed_dir, db_path)

    if not all(p.exists() for p in (paths["orders"], paths["items"], paths["rfm"], paths["meta"], paths["db"])):
        if auto_run_if_missing:
            return run_data_pipeline(processed_dir=processed_dir, db_path=paths["db"])
        raise FileNotFoundError("Processed artifacts missing. Run `python -m src.data_processing.pipeline` first.")

    orders_master = pd.read_csv(
        paths["orders"],
        parse_dates=[
            c
            for c in [
                "order_purchase_timestamp",
                "order_approved_at",
                "order_delivered_carrier_date",
                "order_delivered_customer_date",
                "order_estimated_delivery_date",
            ]
        ],
    )
    order_items_enriched = pd.read_csv(paths["items"], parse_dates=["order_purchase_timestamp"])
    customers_rfm = pd.read_csv(
        paths["rfm"],
        parse_dates=["first_purchase_date", "last_purchase_date"],
    )
    with open(paths["meta"], "r", encoding="utf-8") as f:
        metadata = json.load(f)
    quality_report = {}
    if paths["report"].exists():
        with open(paths["report"], "r", encoding="utf-8") as f:
            quality_report = json.load(f)

    return {
        "metadata": metadata,
        "quality_report": quality_report,
        "orders_master": orders_master,
        "order_items_enriched": order_items_enriched,
        "customers_rfm": customers_rfm,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    result = run_data_pipeline()
    print(json.dumps(result["metadata"], indent=2))
