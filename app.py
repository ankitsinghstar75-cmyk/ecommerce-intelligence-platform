"""E-Commerce Sales & Customer Intelligence Platform — Main Streamlit App."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import streamlit as st

from dashboard.pages.ai_predictive import render_ai_predictive
from dashboard.pages.business_recommendations import render_business_recommendations
from dashboard.pages.customer_analytics import render_customer_analytics
from dashboard.pages.delivery_operations import render_delivery_operations
from dashboard.pages.executive_overview import render_executive_overview
from dashboard.pages.product_analytics import render_product_analytics
from dashboard.pages.sales_analytics import render_sales_analytics
from dashboard.theme import get_theme, inject_custom_css
from src.config import OLIST_KAGGLE_URL, OLIST_REQUIRED_FILES, RAW_DATA_DIR
from src.data_processing.loader import inspect_raw_data_dir
from src.data_processing.pipeline import load_processed_artifacts, run_data_pipeline

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")

st.set_page_config(
    page_title="E-Commerce Intelligence Platform",
    page_icon="💠",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGES = [
    ("🏠  Executive Overview", "overview"),
    ("📈  Sales Analytics", "sales"),
    ("👥  Customer Analytics", "customers"),
    ("📦  Product Analytics", "products"),
    ("🚚  Delivery & Operations", "operations"),
    ("🤖  AI & Predictive Analytics", "ai"),
    ("💡  Business Recommendations", "recommendations"),
]


@st.cache_data(show_spinner="Loading analytics warehouse & SQLite database...")
def get_cached_artifacts(cache_version: int = 1) -> dict:
    return load_processed_artifacts(auto_run_if_missing=True)


def main() -> None:
    if "theme_mode" not in st.session_state:
        st.session_state["theme_mode"] = "dark"
    if "data_version" not in st.session_state:
        st.session_state["data_version"] = 1

    theme = get_theme(st.session_state["theme_mode"])
    inject_custom_css(theme)

    try:
        artifacts = get_cached_artifacts(st.session_state["data_version"])
    except Exception as exc:
        st.error(f"Failed to load data pipeline artifacts: {exc}")
        st.stop()

    orders_master: pd.DataFrame = artifacts["orders_master"]
    items_enriched: pd.DataFrame = artifacts["order_items_enriched"]
    customers_rfm: pd.DataFrame = artifacts["customers_rfm"]
    metadata: dict = artifacts["metadata"]
    quality_report: dict = artifacts.get("quality_report", {})

    # ------------------------------------------------------------------
    # Sidebar Navigation, Theme Switcher & Global Filters
    # ------------------------------------------------------------------
    with st.sidebar:
        st.markdown(
            """
            <div style="padding:0.4rem 0 0.8rem 0;">
                <div style="font-family:'Space Grotesk',sans-serif; font-size:1.22rem; font-weight:700;
                            background:linear-gradient(90deg,#22d3ee,#3b82f6,#a855f7);
                            -webkit-background-clip:text; -webkit-text-fill-color:transparent;">
                    💠 Olist Intelligence
                </div>
                <div style="font-size:0.75rem; opacity:0.68; margin-top:2px;">
                    Sales & Customer Analytics Platform
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Theme toggle
        theme_choice = st.radio(
            "Appearance",
            options=["Dark", "Light"],
            index=0 if st.session_state["theme_mode"] == "dark" else 1,
            horizontal=True,
            label_visibility="collapsed",
        )
        new_mode = theme_choice.lower()
        if new_mode != st.session_state["theme_mode"]:
            st.session_state["theme_mode"] = new_mode
            st.rerun()

        st.divider()
        page_label = st.radio(
            "Navigation",
            options=[p[0] for p in PAGES],
            index=0,
            label_visibility="collapsed",
        )
        active_page = dict(PAGES)[page_label]

        st.divider()
        st.markdown("**Global Filters**")

        min_date = orders_master["order_purchase_timestamp"].min().date()
        max_date = orders_master["order_purchase_timestamp"].max().date()
        date_range = st.date_input(
            "Purchase Date Range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )

        all_regions = sorted(orders_master["region"].dropna().unique().tolist())
        selected_regions = st.multiselect(
            "Macro-Regions",
            options=all_regions,
            default=all_regions,
        )

        all_statuses = sorted(orders_master["order_status"].dropna().unique().tolist())
        selected_statuses = st.multiselect(
            "Order Status",
            options=all_statuses,
            default=all_statuses,
        )

        # Apply filters safely
        if isinstance(date_range, tuple) and len(date_range) == 2:
            d_start, d_end = date_range
        else:
            d_start, d_end = min_date, max_date

        mask_orders = (
            (orders_master["order_purchase_timestamp"].dt.date >= d_start)
            & (orders_master["order_purchase_timestamp"].dt.date <= d_end)
            & (orders_master["region"].isin(selected_regions))
            & (orders_master["order_status"].isin(selected_statuses))
        )
        orders_filtered = orders_master[mask_orders].copy()

        mask_items = (
            (items_enriched["order_purchase_timestamp"].dt.date >= d_start)
            & (items_enriched["order_purchase_timestamp"].dt.date <= d_end)
            & (items_enriched["region"].isin(selected_regions))
            & (items_enriched["order_status"].isin(selected_statuses))
        )
        items_filtered = items_enriched[mask_items].copy()

        valid_filtered_custs = set(orders_filtered["customer_unique_id"].dropna().unique())
        rfm_filtered = customers_rfm[
            customers_rfm["customer_unique_id"].isin(valid_filtered_custs)
        ].copy()

        st.divider()
        # Dataset provenance & setup panel
        if metadata.get("is_synthetic", True):
            st.warning("Using **Synthetic Demo Data**. Place real Olist CSVs in `data/raw/` to switch automatically.")
        else:
            st.success("Loaded **Real Olist Dataset**.")

        with st.expander("📂 Dataset Setup & Upload"):
            raw_status = inspect_raw_data_dir(RAW_DATA_DIR)
            st.markdown(
                f"Download the **Brazilian E-Commerce Public Dataset by Olist** from [Kaggle]({OLIST_KAGGLE_URL}) "
                f"and place the CSVs inside:\n`{RAW_DATA_DIR}`"
            )
            st.caption(
                f"Detected {len(raw_status['present_files'])}/{len(OLIST_REQUIRED_FILES)} files in `data/raw/`."
            )
            uploaded = st.file_uploader(
                "Or upload Olist CSV files directly",
                type=["csv"],
                accept_multiple_files=True,
                key="olist_uploader",
            )
            if uploaded:
                saved_count = 0
                RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
                for uf in uploaded:
                    if uf.name in OLIST_REQUIRED_FILES.values():
                        (RAW_DATA_DIR / uf.name).write_bytes(uf.getvalue())
                        saved_count += 1
                if saved_count > 0:
                    st.success(f"Saved {saved_count} Olist CSV file(s). Click Rebuild Pipeline below.")

            if st.button("🔄 Rebuild Data Pipeline", width="stretch"):
                with st.spinner("Running ETL, feature engineering & SQLite build..."):
                    run_data_pipeline(force_rebuild=True)
                    st.cache_data.clear()
                    st.session_state["data_version"] += 1
                st.rerun()

    # ------------------------------------------------------------------
    # Route Active Page
    # ------------------------------------------------------------------
    if active_page == "overview":
        render_executive_overview(orders_filtered, items_filtered, metadata, quality_report, theme)
    elif active_page == "sales":
        render_sales_analytics(orders_filtered, items_filtered, metadata, theme)
    elif active_page == "customers":
        render_customer_analytics(orders_filtered, rfm_filtered, metadata, theme)
    elif active_page == "products":
        render_product_analytics(items_filtered, metadata, theme)
    elif active_page == "operations":
        render_delivery_operations(orders_filtered, metadata, theme)
    elif active_page == "ai":
        render_ai_predictive(orders_filtered, rfm_filtered, metadata, theme)
    elif active_page == "recommendations":
        render_business_recommendations(orders_filtered, items_filtered, rfm_filtered, metadata)


if __name__ == "__main__":
    main()
