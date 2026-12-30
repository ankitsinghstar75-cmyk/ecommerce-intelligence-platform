"""Unit & data-validation tests for the ETL pipeline and error handling."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data_processing.cleaner import (
    build_master_tables,
    clean_tables,
    detect_outliers_iqr,
    validate_core_tables,
)
from src.data_processing.loader import inspect_raw_data_dir, load_olist_datasets
from src.data_processing.pipeline import run_data_pipeline
from src.data_processing.synthetic_generator import (
    generate_synthetic_olist_tables,
    save_synthetic_csvs,
)


def test_synthetic_generator_schema_and_determinism():
    t1 = generate_synthetic_olist_tables(n_customers=120, n_orders=200, seed=7)
    t2 = generate_synthetic_olist_tables(n_customers=120, n_orders=200, seed=7)
    assert set(t1.keys()) == set(t2.keys())
    assert len(t1["orders"]) == len(t2["orders"])
    pd.testing.assert_frame_equal(t1["orders"], t2["orders"])


def test_missing_files_handling(tmp_path: Path):
    status = inspect_raw_data_dir(tmp_path)
    assert status["core_complete"] is False
    assert len(status["missing_files"]) == 9

    with pytest.raises(FileNotFoundError):
        load_olist_datasets(raw_dir=tmp_path, allow_synthetic_fallback=False)

    tables, is_syn, msg = load_olist_datasets(raw_dir=tmp_path, allow_synthetic_fallback=True)
    assert is_syn is True
    assert "SYNTHETIC" in msg.upper()
    assert "orders" in tables and not tables["orders"].empty


def test_empty_dataset_validation():
    empty_tables = {
        "orders": pd.DataFrame(),
        "order_items": pd.DataFrame(),
        "customers": pd.DataFrame(),
        "products": pd.DataFrame(),
        "payments": pd.DataFrame(),
    }
    with pytest.raises(ValueError, match="missing or empty"):
        validate_core_tables(empty_tables)


def test_invalid_schema_validation():
    bad_tables = {
        "orders": pd.DataFrame({"wrong_col": [1, 2]}),
        "order_items": pd.DataFrame({"order_id": [1]}),
        "customers": pd.DataFrame({"customer_id": [1]}),
        "products": pd.DataFrame({"product_id": [1]}),
        "payments": pd.DataFrame({"order_id": [1]}),
    }
    with pytest.raises(ValueError, match="missing required columns"):
        validate_core_tables(bad_tables)


def test_cleaning_deduplicates_and_handles_negative_prices():
    tables = generate_synthetic_olist_tables(n_customers=80, n_orders=120, seed=99)
    raw_order_rows = len(tables["orders"])
    # Inject invalid negative price row
    bad_item = tables["order_items"].iloc[[0]].copy()
    bad_item["order_item_id"] = 999
    bad_item["price"] = -50.0
    tables["order_items"] = pd.concat([tables["order_items"], bad_item], ignore_index=True)

    cleaned, report = clean_tables(tables)
    assert len(cleaned["orders"]) < raw_order_rows  # duplicates removed
    assert (cleaned["order_items"]["price"] >= 0).all()
    assert cleaned["products"]["product_category_name"].isna().sum() == 0
    assert report["duplicates_removed"]["orders"] >= 2


def test_outlier_detection_iqr():
    s = pd.Series([10, 12, 11, 13, 12, 11, 10, 14, 15, 250])
    res = detect_outliers_iqr(s)
    assert res["outlier_count"] >= 1
    assert res["upper"] < 250

    empty_res = detect_outliers_iqr(pd.Series(dtype=float))
    assert empty_res["outlier_count"] == 0


def test_build_master_tables_features():
    tables = generate_synthetic_olist_tables(n_customers=100, n_orders=180, seed=12)
    cleaned, _ = clean_tables(tables)
    orders_m, items_e, rfm = build_master_tables(cleaned)

    for col in [
        "order_revenue",
        "purchase_month",
        "delivery_days",
        "is_late_delivery",
        "is_valid_sale",
        "is_repeat_customer",
        "customer_type",
        "region",
    ]:
        assert col in orders_m.columns
    assert "category_english" in items_e.columns
    assert {"recency_days", "frequency", "monetary", "avg_order_value"}.issubset(rfm.columns)
    assert (rfm["monetary"] >= 0).all()


def test_end_to_end_pipeline_run(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    db_path = proc_dir / "test_olist.db"
    raw_dir.mkdir()
    result = run_data_pipeline(raw_dir=raw_dir, processed_dir=proc_dir, db_path=db_path)

    assert db_path.exists()
    assert (proc_dir / "orders_master.csv").exists()
    assert (proc_dir / "order_items_enriched.csv").exists()
    assert (proc_dir / "customers_rfm.csv").exists()
    assert result["metadata"]["is_synthetic"] is True
    assert result["metadata"]["total_orders"] > 0
    assert result["metadata"]["reused_cache"] is False

    # Second run with unchanged inputs skips recomputation
    second = run_data_pipeline(raw_dir=raw_dir, processed_dir=proc_dir, db_path=db_path)
    assert second["metadata"]["reused_cache"] is True
    assert second["metadata"]["generated_at_utc"] == result["metadata"]["generated_at_utc"]
    assert second["metadata"]["total_orders"] == result["metadata"]["total_orders"]

    # Explicit force_rebuild=True executes a fresh rebuild
    forced = run_data_pipeline(
        raw_dir=raw_dir,
        processed_dir=proc_dir,
        db_path=db_path,
        force_rebuild=True,
    )
    assert forced["metadata"]["reused_cache"] is False


def test_real_csv_upload_and_pipeline_invalidation(tmp_path: Path):
    """Simulate uploading all 9 Olist-schema CSVs and verify real-mode ETL + cache invalidation."""
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    db_path = proc_dir / "real_test.db"

    # Save valid Olist-schema CSV files into raw_dir (simulating Kaggle download or sidebar upload)
    save_synthetic_csvs(output_dir=raw_dir)
    status = inspect_raw_data_dir(raw_dir)
    assert status["all_complete"] is True
    assert status["core_complete"] is True
    assert len(status["present_files"]) == 9

    # Pipeline must succeed with fallback disabled and detect real-file mode
    first = run_data_pipeline(
        raw_dir=raw_dir,
        processed_dir=proc_dir,
        db_path=db_path,
        allow_synthetic_fallback=False,
    )
    assert first["metadata"]["is_synthetic"] is False
    assert "Real Olist Dataset" in first["metadata"]["source_label"]
    assert first["metadata"]["reused_cache"] is False

    # Unchanged CSVs reuse cached processed artifacts
    second = run_data_pipeline(
        raw_dir=raw_dir,
        processed_dir=proc_dir,
        db_path=db_path,
        allow_synthetic_fallback=False,
    )
    assert second["metadata"]["reused_cache"] is True

    # Modifying a CSV invalidates the raw_fingerprint and triggers a fresh rebuild
    orders_csv = raw_dir / "olist_orders_dataset.csv"
    df_orders = pd.read_csv(orders_csv)
    # Drop 5 rows so at least 3 unique (non-duplicate) orders are removed
    df_orders.iloc[:-5].to_csv(orders_csv, index=False)

    third = run_data_pipeline(
        raw_dir=raw_dir,
        processed_dir=proc_dir,
        db_path=db_path,
        allow_synthetic_fallback=False,
    )
    assert third["metadata"]["reused_cache"] is False
    assert third["metadata"]["total_orders"] < first["metadata"]["total_orders"]
