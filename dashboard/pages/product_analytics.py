"""Page 4: Product Analytics dashboard view."""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.theme import render_hero, render_kpi_cards, render_section_header, style_plotly_fig
from src.config import CHART_COLORWAY


def render_product_analytics(
    items_filtered: pd.DataFrame,
    metadata: Dict[str, Any],
    theme: Dict[str, str],
) -> None:
    render_hero(
        "Product Analytics",
        "SKU velocity, Pareto revenue concentration, category benchmarking, and long-tail product optimization.",
        is_synthetic=bool(metadata.get("is_synthetic", True)),
    )

    valid_items = items_filtered[items_filtered["is_valid_sale"]].copy()
    if valid_items.empty:
        st.warning("No product sales match the current filter selection.")
        return

    prod_summary = (
        valid_items.groupby(["product_id", "category_english"], as_index=False)
        .agg(
            units_sold=("order_item_id", "count"),
            orders=("order_id", "nunique"),
            revenue=("price", "sum"),
            freight=("freight_value", "sum"),
            avg_price=("price", "mean"),
            avg_review=("review_score", "mean"),
        )
        .sort_values("revenue", ascending=False)
        .reset_index(drop=True)
    )
    total_rev = float(prod_summary["revenue"].sum())
    prod_summary["revenue_share_pct"] = 100.0 * prod_summary["revenue"] / max(1e-6, total_rev)
    prod_summary["cum_revenue_pct"] = prod_summary["revenue_share_pct"].cumsum()
    skus_80 = int((prod_summary["cum_revenue_pct"] <= 80.0).sum()) + 1
    skus_80_pct = 100.0 * skus_80 / max(1, len(prod_summary))

    cat_summary = (
        valid_items.groupby("category_english", as_index=False)
        .agg(
            revenue=("price", "sum"),
            units_sold=("order_item_id", "count"),
            avg_price=("price", "mean"),
            freight=("freight_value", "sum"),
            avg_review=("review_score", "mean"),
            unique_skus=("product_id", "nunique"),
        )
        .sort_values("revenue", ascending=False)
    )
    cat_summary["freight_ratio_pct"] = (
        100.0 * cat_summary["freight"] / cat_summary["revenue"].clip(lower=1e-6)
    ).round(1)

    render_kpi_cards(
        [
            {"label": "Active SKUs", "value": f"{len(prod_summary):,}", "delta": f"{len(cat_summary)} categories", "icon": "🏷️"},
            {"label": "Top Category", "value": str(cat_summary.iloc[0]["category_english"])[:16], "delta": f"R$ {cat_summary.iloc[0]['revenue']:,.0f}", "delta_class": "pos", "icon": "🏆"},
            {"label": "Pareto 80% Rule", "value": f"{skus_80_pct:.1f}% SKUs", "delta": f"{skus_80:,} SKUs drive 80% rev", "icon": "📐"},
            {"label": "Median SKU Price", "value": f"R$ {prod_summary['avg_price'].median():,.2f}", "delta": f"Avg rating: {prod_summary['avg_review'].mean():.2f}★", "icon": "💰"},
        ]
    )

    # Category Bubble Comparison & Pareto Curve
    c1, c2 = st.columns([1.2, 1])
    with c1:
        fig_bub = px.scatter(
            cat_summary.head(18),
            x="units_sold",
            y="avg_price",
            size="revenue",
            color="avg_review",
            hover_name="category_english",
            size_max=48,
            color_continuous_scale=[[0, "#f43f5e"], [0.5, "#a855f7"], [1, "#22d3ee"]],
            labels=dict(units_sold="Units Sold", avg_price="Avg Unit Price (R$)", avg_review="Avg Rating"),
        )
        st.plotly_chart(style_plotly_fig(fig_bub, theme, "Category Matrix: Volume vs. Price vs. Rating", height=400), width="stretch")

    with c2:
        pareto_df = prod_summary.copy()
        pareto_df["sku_rank_pct"] = 100.0 * (pareto_df.index + 1) / len(pareto_df)
        fig_par = go.Figure()
        fig_par.add_trace(
            go.Scatter(
                x=pareto_df["sku_rank_pct"],
                y=pareto_df["cum_revenue_pct"],
                mode="lines",
                fill="tozeroy",
                fillcolor="rgba(99, 102, 241, 0.18)",
                line=dict(color="#22d3ee", width=3),
                name="Cumulative Revenue %",
                hovertemplate="Top %{x:.1f}% SKUs → %{y:.1f}% Revenue<extra></extra>",
            )
        )
        fig_par.add_hline(y=80, line_dash="dash", line_color="#a855f7", annotation_text="80% Revenue Threshold")
        fig_par.update_layout(xaxis_title="% of Catalog SKUs (Ranked)", yaxis_title="Cumulative Revenue Share (%)")
        st.plotly_chart(style_plotly_fig(fig_par, theme, "Pareto Product Revenue Concentration", height=400), width="stretch")

    # Best-selling vs Low-performing products tabs
    tab_best, tab_low, tab_cat = st.tabs(["🏆 Best-Selling Products", "📉 Low-Performing Products", "📊 Category Comparison Table"])
    with tab_best:
        top_n = prod_summary.head(15).copy()
        fig_best = px.bar(
            top_n.sort_values("revenue"),
            x="revenue",
            y="product_id",
            orientation="h",
            color="category_english",
            color_discrete_sequence=CHART_COLORWAY,
        )
        fig_best.update_layout(xaxis_title="Product Revenue (R$)", yaxis_title="")
        st.plotly_chart(style_plotly_fig(fig_best, theme, "Top 15 Best-Selling Products", height=400), width="stretch")
        best_disp = top_n[["product_id", "category_english", "units_sold", "revenue", "avg_price", "avg_review", "revenue_share_pct"]].round(2)
        best_disp.columns = ["Product ID", "Category", "Units Sold", "Revenue (R$)", "Avg Price (R$)", "Avg Rating", "Rev Share (%)"]
        st.dataframe(best_disp, width="stretch", hide_index=True)

    with tab_low:
        st.caption("Bottom 20 active SKUs by revenue — candidates for bundling, merchandising refresh, or catalog pruning.")
        low_n = prod_summary.tail(20).sort_values("revenue", ascending=True).copy()
        low_disp = low_n[["product_id", "category_english", "units_sold", "revenue", "avg_price", "avg_review"]].round(2)
        low_disp.columns = ["Product ID", "Category", "Units Sold", "Revenue (R$)", "Avg Price (R$)", "Avg Rating"]
        st.dataframe(low_disp, width="stretch", hide_index=True)

    with tab_cat:
        render_section_header("Full Category Benchmark", "📋")
        cat_disp = cat_summary.copy()
        cat_disp["revenue_share_pct"] = (100.0 * cat_disp["revenue"] / max(1e-6, cat_disp["revenue"].sum())).round(2)
        cat_disp = cat_disp[["category_english", "unique_skus", "units_sold", "revenue", "revenue_share_pct", "avg_price", "freight_ratio_pct", "avg_review"]].round(2)
        cat_disp.columns = ["Category", "SKUs", "Units Sold", "Revenue (R$)", "Rev Share (%)", "Avg Price (R$)", "Freight/Rev (%)", "Avg Rating"]
        st.dataframe(cat_disp, width="stretch", hide_index=True)
