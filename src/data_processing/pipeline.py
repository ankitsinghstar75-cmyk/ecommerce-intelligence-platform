"""End-to-end orchestration pipeline: load -> clean -> feature engineer -> save CSV & SQLite."""

from __future__ import annotations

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
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    SQLITE_DB_PATH,
    ensure_directories,
)
from src.data_processing.cleaner import build_master_tables, clean_tables
from src.data_processing.loader import load_olist_datasets

logger = logging.getLogger(__name__)


def run_data_pipeline(
    raw_dir: Path = RAW_DATA_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
    db_path: Path = SQLITE_DB_PATH,
    allow_synthetic_fallback: bool = True,
) -> Dict[str, Any]:
    """Execute the full ETL pipeline and persist cleaned artifacts & SQLite database."""
    ensure_directories()
    processed_dir.mkdir(parents=True, exist_ok=True)

    raw_tables, is_synthetic, source_message = load_olist_datasets(
        raw_dir=raw_dir,
        allow_synthetic_fallback=allow_synthetic_fallback,
    )
    cleaned_tables, quality_report = clean_tables(raw_tables)
    orders_master, order_items_enriched, customers_rfm = build_master_tables(cleaned_tables)

    # Save processed CSV outputs
    orders_path = processed_dir / CLEAN_ORDERS_PATH.name
    items_path = processed_dir / CLEAN_ITEMS_PATH.name
    rfm_path = processed_dir / CUSTOMERS_RFM_PATH.name
    report_path = processed_dir / DATA_QUALITY_REPORT_PATH.name
    meta_path = processed_dir / METADATA_PATH.name

    orders_master.to_csv(orders_path, index=False)
    order_items_enriched.to_csv(items_path, index=False)
    customers_rfm.to_csv(rfm_path, index=False)

    # Build normalized + analytical SQLite database
    build_sqlite_database(
        cleaned_tables=cleaned_tables,
        orders_master=orders_master,
        order_items_enriched=order_items_enriched,
        customers_rfm=customers_rfm,
        db_path=db_path,
    )

    valid_orders = orders_master[orders_master["is_valid_sale"]]
    metadata: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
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
        "db_path": str(db_path),
    }

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(quality_report, f, indent=2)
    with open(meta_path, "w", encoding="utf-8") as f:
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
    auto_run_if_missing: bool = True,
) -> Dict[str, Any]:
    """Load pre-processed CSVs and metadata, running the pipeline if missing."""
    orders_path = processed_dir / CLEAN_ORDERS_PATH.name
    items_path = processed_dir / CLEAN_ITEMS_PATH.name
    rfm_path = processed_dir / CUSTOMERS_RFM_PATH.name
    report_path = processed_dir / DATA_QUALITY_REPORT_PATH.name
    meta_path = processed_dir / METADATA_PATH.name

    if not all(p.exists() for p in (orders_path, items_path, rfm_path, meta_path, SQLITE_DB_PATH)):
        if auto_run_if_missing:
            return run_data_pipeline(processed_dir=processed_dir)
        raise FileNotFoundError("Processed artifacts missing. Run `python -m src.data_processing.pipeline` first.")

    orders_master = pd.read_csv(
        orders_path,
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
    order_items_enriched = pd.read_csv(items_path, parse_dates=["order_purchase_timestamp"])
    customers_rfm = pd.read_csv(
        rfm_path,
        parse_dates=["first_purchase_date", "last_purchase_date"],
    )
    with open(meta_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    quality_report = {}
    if report_path.exists():
        with open(report_path, "r", encoding="utf-8") as f:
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
