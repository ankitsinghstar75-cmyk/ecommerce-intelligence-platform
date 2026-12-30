"""Tests for SQL analytics engine, EDA, ML models, and business recommendations."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.analytics.eda import compute_eda_summary
from src.analytics.recommendations import generate_business_recommendations
from src.analytics.sql_engine import execute_all_analytics_queries, run_sql_query
from src.data_processing.pipeline import run_data_pipeline
from src.ml.customer_segmentation import run_customer_segmentation
from src.ml.sales_forecasting import run_sales_forecasting


@pytest.fixture(scope="module")
def pipeline_ctx(tmp_path_factory):
    base = tmp_path_factory.mktemp("olist_ctx")
    raw_dir = base / "raw"
    proc_dir = base / "processed"
    db_path = proc_dir / "test_warehouse.db"
    raw_dir.mkdir()
    ctx = run_data_pipeline(raw_dir=raw_dir, processed_dir=proc_dir, db_path=db_path)
    ctx["db_path"] = db_path
    return ctx


def test_all_sql_queries_execute_cleanly(pipeline_ctx):
    results = execute_all_analytics_queries(db_path=pipeline_ctx["db_path"])
    expected_queries = {
        "executive_kpis",
        "monthly_sales_trends",
        "top_10_products",
        "top_categories",
        "customer_distribution_by_region",
        "state_wise_sales",
        "payment_method_analysis",
        "order_status_breakdown",
        "delivery_performance_by_region",
        "repeat_customer_analysis",
        "monthly_new_vs_returning",
        "review_score_vs_delivery",
    }
    assert expected_queries.issubset(set(results.keys()))
    for name, df in results.items():
        assert isinstance(df, pd.DataFrame), f"{name} did not return DataFrame"
        assert not df.empty, f"SQL query '{name}' returned empty results"

    # Cross-check SQL KPI matches Pandas total revenue
    sql_rev = float(results["executive_kpis"].iloc[0]["total_revenue"])
    assert abs(sql_rev - pipeline_ctx["metadata"]["total_revenue"]) < 1.0


def test_sql_missing_db_raises():
    with pytest.raises(FileNotFoundError):
        run_sql_query("SELECT 1", db_path=Path("nonexistent_12345.db"))


def test_eda_summary_and_recommendations(pipeline_ctx):
    eda = compute_eda_summary(
        pipeline_ctx["orders_master"],
        pipeline_ctx["order_items_enriched"],
        pipeline_ctx["customers_rfm"],
    )
    assert "univariate_stats" in eda and not eda["univariate_stats"].empty
    assert "corr_matrix" in eda and not eda["corr_matrix"].empty

    recs = generate_business_recommendations(
        pipeline_ctx["orders_master"],
        pipeline_ctx["order_items_enriched"],
        pipeline_ctx["customers_rfm"],
        is_synthetic=True,
    )
    assert len(recs["findings"]) == 4
    assert len(recs["revenue"]) == 3
    assert len(recs["retention"]) == 3
    assert len(recs["operations"]) == 3


def test_sales_forecasting_evaluation(pipeline_ctx):
    fc = run_sales_forecasting(pipeline_ctx["orders_master"], horizon_weeks=6)
    assert len(fc["metrics"]) == 4
    assert set(["model", "mae", "rmse", "mape_pct"]).issubset(fc["metrics"].columns)
    assert len(fc["future_forecast"]) == 6
    assert (fc["future_forecast"]["upper_80"] >= fc["future_forecast"]["lower_80"]).all()

    # Too-short history raises cleanly
    tiny = pipeline_ctx["orders_master"].head(5)
    with pytest.raises(ValueError, match="at least 20 weekly"):
        run_sales_forecasting(tiny)


def test_customer_segmentation_rfm(pipeline_ctx):
    seg_df, seg_summary, eval_info = run_customer_segmentation(
        pipeline_ctx["customers_rfm"], n_clusters=4
    )
    assert "segment" in seg_df.columns
    assert seg_summary["customers"].sum() == len(seg_df)
    assert -1.0 <= eval_info["selected_silhouette"] <= 1.0
    assert len(eval_info["k_evaluation"]) >= 4

    with pytest.raises(ValueError, match="Insufficient"):
        run_customer_segmentation(pipeline_ctx["customers_rfm"].head(3), n_clusters=4)
