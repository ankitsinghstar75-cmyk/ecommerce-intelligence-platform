"""Page 1: Executive Overview dashboard view."""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.theme import render_hero, render_kpi_cards, render_section_header, style_plotly_fig
from src.config import CHART_COLORWAY


def render_executive_overview(
    orders_filtered: pd.DataFrame,
    items_filtered: pd.DataFrame,
    metadata: Dict[str, Any],
    quality_report: Dict[str, Any],
    theme: Dict[str, str],
) -> None:
    is_syn = bool(metadata.get("is_synthetic", True))
    render_hero(
        "Executive Overview",
        "High-level revenue velocity, customer acquisition, fulfillment health, and operational KPIs.",
        is_synthetic=is_syn,
    )

    valid = orders_filtered[orders_filtered["is_valid_sale"]].copy()
    if valid.empty:
        st.warning("No valid orders match the current filter selection. Try widening your date or region filters.")
        return

    total_rev = float(valid["order_revenue"].sum())
    total_orders = int(valid["order_id"].nunique())
    aov = float(valid["order_revenue"].mean())
    total_cust = int(valid["customer_unique_id"].nunique())
    avg_review = float(valid["review_score"].mean()) if valid["review_score"].notna().any() else 0.0
    delivered = valid[valid["order_status"] == "delivered"]
    late_pct = float(100.0 * delivered["is_late_delivery"].mean()) if not delivered.empty else 0.0

    # Month-over-Month revenue delta (last complete month vs prior month)
    monthly = (
        valid.groupby("purchase_month", as_index=False)
        .agg(
            revenue=("order_revenue", "sum"),
            orders=("order_id", "nunique"),
            customers=("customer_unique_id", "nunique"),
            aov=("order_revenue", "mean"),
        )
        .sort_values("purchase_month")
    )
    mom_delta_text = "Baseline period"
    mom_cls = ""
    if len(monthly) >= 2:
        prev_rev = float(monthly.iloc[-2]["revenue"])
        curr_rev = float(monthly.iloc[-1]["revenue"])
        if prev_rev > 0:
            pct = 100.0 * (curr_rev - prev_rev) / prev_rev
            arrow = "▲" if pct >= 0 else "▼"
            mom_delta_text = f"{arrow} {abs(pct):.1f}% vs prior month"
            mom_cls = "pos" if pct >= 0 else "neg"

    render_kpi_cards(
        [
            {"label": "Total Revenue", "value": f"R$ {total_rev/1000:,.1f}K" if total_rev >= 100000 else f"R$ {total_rev:,.0f}", "delta": mom_delta_text, "delta_class": mom_cls, "icon": "💎"},
            {"label": "Total Orders", "value": f"{total_orders:,}", "delta": f"{len(monthly)} active months", "delta_class": "pos", "icon": "🛒"},
            {"label": "Avg Order Value", "value": f"R$ {aov:,.2f}", "delta": "Across valid sales", "delta_class": "", "icon": "💳"},
            {"label": "Unique Customers", "value": f"{total_cust:,}", "delta": f"{(total_orders/max(1,total_cust)):.2f} orders / buyer", "delta_class": "pos", "icon": "👥"},
            {"label": "Customer Rating", "value": f"{avg_review:.2f} / 5", "delta": f"Late rate: {late_pct:.1f}%", "delta_class": "warn" if late_pct > 10 else "pos", "icon": "⭐"},
        ]
    )

    # Row 1: Monthly Revenue & Order Volume Dual-Axis + Revenue by Region
    col_l, col_r = st.columns([1.65, 1])
    with col_l:
        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                x=monthly["purchase_month"],
                y=monthly["revenue"],
                name="Revenue (R$)",
                marker=dict(
                    color=monthly["revenue"],
                    colorscale=[[0, "#3b82f6"], [0.5, "#6366f1"], [1, "#22d3ee"]],
                    line=dict(width=0),
                ),
                opacity=0.88,
                hovertemplate="<b>%{x}</b><br>Revenue: R$ %{y:,.2f}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=monthly["purchase_month"],
                y=monthly["orders"],
                name="Orders",
                yaxis="y2",
                mode="lines+markers",
                line=dict(color="#a855f7", width=3),
                marker=dict(size=7, color="#22d3ee", line=dict(color="#a855f7", width=1.5)),
                hovertemplate="<b>%{x}</b><br>Orders: %{y:,}<extra></extra>",
            )
        )
        fig.update_layout(
            yaxis=dict(title="Revenue (R$)", tickprefix="R$ "),
            yaxis2=dict(title="Orders", overlaying="y", side="right", showgrid=False),
            xaxis_title="Month",
        )
        st.plotly_chart(style_plotly_fig(fig, theme, "Monthly Revenue & Order Velocity", height=400), width="stretch")

    with col_r:
        reg = (
            valid.groupby("region", as_index=False)["order_revenue"]
            .sum()
            .sort_values("order_revenue", ascending=False)
        )
        fig_donut = px.pie(
            reg,
            names="region",
            values="order_revenue",
            hole=0.58,
            color_discrete_sequence=CHART_COLORWAY,
        )
        fig_donut.update_traces(
            textposition="outside",
            textinfo="percent+label",
            hovertemplate="<b>%{label}</b><br>R$ %{value:,.2f} (%{percent})<extra></extra>",
        )
        fig_donut.update_layout(showlegend=False)
        st.plotly_chart(style_plotly_fig(fig_donut, theme, "Revenue Share by Region", height=400), width="stretch")

    # Row 2: Monthly AOV Trend + Top 8 Categories
    c1, c2 = st.columns([1, 1.15])
    with c1:
        fig_aov = px.area(
            monthly,
            x="purchase_month",
            y="aov",
            markers=True,
            color_discrete_sequence=["#22d3ee"],
        )
        fig_aov.update_traces(
            fillcolor="rgba(34, 211, 238, 0.16)",
            line=dict(width=2.6),
            hovertemplate="<b>%{x}</b><br>AOV: R$ %{y:,.2f}<extra></extra>",
        )
        fig_aov.update_layout(yaxis_title="Avg Order Value (R$)", xaxis_title="Month")
        st.plotly_chart(style_plotly_fig(fig_aov, theme, "Monthly Average Order Value (AOV)", height=340), width="stretch")

    with c2:
        valid_items = items_filtered[items_filtered["is_valid_sale"]]
        top_cats = (
            valid_items.groupby("category_english", as_index=False)["price"]
            .sum()
            .sort_values("price", ascending=False)
            .head(8)
            .sort_values("price", ascending=True)
        )
        fig_cat = px.bar(
            top_cats,
            x="price",
            y="category_english",
            orientation="h",
            color="price",
            color_continuous_scale=[[0, "#6366f1"], [0.55, "#3b82f6"], [1, "#22d3ee"]],
        )
        fig_cat.update_layout(coloraxis_showscale=False, xaxis_title="Item Revenue (R$)", yaxis_title="")
        fig_cat.update_traces(hovertemplate="<b>%{y}</b><br>R$ %{x:,.2f}<extra></extra>")
        st.plotly_chart(style_plotly_fig(fig_cat, theme, "Top 8 Categories by Revenue", height=340), width="stretch")

    # Monthly KPI Summary Table
    render_section_header("Monthly Performance Breakdown", "▤")
    disp = monthly.copy()
    disp["mom_growth_pct"] = disp["revenue"].pct_change().mul(100).round(2)
    disp.columns = ["Month", "Revenue (R$)", "Orders", "Unique Customers", "AOV (R$)", "MoM Growth (%)"]
    st.dataframe(disp.sort_values("Month", ascending=False), width="stretch", hide_index=True)

    # Data Pipeline & Quality Summary
    with st.expander("🔍 Data Source & Quality Audit Summary"):
        st.markdown(f"**Source:** {metadata.get('source_label', 'Unknown')}  \n**Date Coverage:** `{metadata.get('date_min')}` → `{metadata.get('date_max')}`")
        st.caption(metadata.get("source_message", ""))
        if quality_report and "duplicates_removed" in quality_report:
            dup_rows = [
                {
                    "Table": t,
                    "Raw Rows": quality_report["raw_audit"][t]["rows"],
                    "Clean Rows": quality_report["clean_audit"][t]["rows"],
                    "Duplicates Removed": quality_report["duplicates_removed"][t],
                    "Raw Missing Cells": quality_report["raw_audit"][t]["total_missing"],
                }
                for t in quality_report["raw_audit"]
            ]
            st.dataframe(pd.DataFrame(dup_rows), width="stretch", hide_index=True)
