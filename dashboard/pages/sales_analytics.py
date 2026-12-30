"""Page 2: Sales Analytics dashboard view."""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.theme import render_hero, render_kpi_cards, render_section_header, style_plotly_fig
from src.config import CHART_COLORWAY


def render_sales_analytics(
    orders_filtered: pd.DataFrame,
    items_filtered: pd.DataFrame,
    metadata: Dict[str, Any],
    theme: Dict[str, str],
) -> None:
    render_hero(
        "Sales Analytics",
        "Granular revenue trends, daily velocity, seasonality heatmaps, payment behavior, and top sellers.",
        is_synthetic=bool(metadata.get("is_synthetic", True)),
    )

    valid = orders_filtered[orders_filtered["is_valid_sale"]].copy()
    valid_items = items_filtered[items_filtered["is_valid_sale"]].copy()
    if valid.empty:
        st.warning("No valid sales match the current filters.")
        return

    daily = (
        valid.groupby("purchase_date", as_index=False)
        .agg(revenue=("order_revenue", "sum"), orders=("order_id", "nunique"))
        .sort_values("purchase_date")
    )
    daily["purchase_date_dt"] = pd.to_datetime(daily["purchase_date"])
    daily["ma_7"] = daily["revenue"].rolling(7, min_periods=1).mean()
    daily["ma_30"] = daily["revenue"].rolling(30, min_periods=1).mean()

    peak_day = daily.loc[daily["revenue"].idxmax()]
    total_freight = float(valid["freight_total"].sum())
    freight_pct = 100.0 * total_freight / max(1e-6, float(valid["order_revenue"].sum()))

    render_kpi_cards(
        [
            {"label": "Daily Avg Revenue", "value": f"R$ {daily['revenue'].mean():,.0f}", "delta": f"{len(daily):,} selling days", "icon": "📈"},
            {"label": "Peak Sales Day", "value": f"R$ {peak_day['revenue']:,.0f}", "delta": str(peak_day["purchase_date"]), "delta_class": "pos", "icon": "🚀"},
            {"label": "Total Items Sold", "value": f"{len(valid_items):,}", "delta": f"{(len(valid_items)/max(1,len(valid))):.2f} items / order", "icon": "📦"},
            {"label": "Freight Share", "value": f"{freight_pct:.1f}%", "delta": f"R$ {total_freight:,.0f} shipping", "icon": "🚚"},
        ]
    )

    # Daily revenue trend with 7D / 30D moving averages
    fig_daily = go.Figure()
    fig_daily.add_trace(
        go.Scatter(
            x=daily["purchase_date_dt"],
            y=daily["revenue"],
            name="Daily Revenue",
            mode="lines",
            line=dict(color="rgba(59,130,246,0.45)", width=1.4),
            hovertemplate="%{x|%Y-%m-%d}<br>Daily: R$ %{y:,.2f}<extra></extra>",
        )
    )
    fig_daily.add_trace(
        go.Scatter(
            x=daily["purchase_date_dt"],
            y=daily["ma_7"],
            name="7-Day Moving Avg",
            mode="lines",
            line=dict(color="#22d3ee", width=2.4),
        )
    )
    fig_daily.add_trace(
        go.Scatter(
            x=daily["purchase_date_dt"],
            y=daily["ma_30"],
            name="30-Day Moving Avg",
            mode="lines",
            line=dict(color="#a855f7", width=2.6, dash="solid"),
        )
    )
    fig_daily.update_layout(yaxis_title="Revenue (R$)", xaxis_title="Date")
    st.plotly_chart(style_plotly_fig(fig_daily, theme, "Daily Sales Trend & Moving Averages", height=390), width="stretch")

    # Day of Week x Hour Heatmap & Payment Analysis
    c1, c2 = st.columns([1.35, 1])
    with c1:
        dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        heat = (
            valid.groupby(["purchase_day_of_week", "purchase_hour"], as_index=False)["order_id"]
            .nunique()
            .pivot(index="purchase_day_of_week", columns="purchase_hour", values="order_id")
            .reindex(dow_order)
            .fillna(0)
        )
        fig_heat = px.imshow(
            heat,
            color_continuous_scale=[[0, "#0f172a"], [0.35, "#3b82f6"], [0.7, "#8b5cf6"], [1, "#22d3ee"]],
            aspect="auto",
            labels=dict(x="Hour of Day (0–23)", y="Day of Week", color="Orders"),
        )
        st.plotly_chart(style_plotly_fig(fig_heat, theme, "Order Activity Heatmap (Day × Hour)", height=350), width="stretch")

    with c2:
        pay = (
            valid.groupby("primary_payment_type", as_index=False)
            .agg(
                revenue=("order_revenue", "sum"),
                orders=("order_id", "nunique"),
                avg_installments=("payment_installments", "mean"),
            )
            .sort_values("revenue", ascending=False)
        )
        fig_pay = px.bar(
            pay,
            x="primary_payment_type",
            y="revenue",
            color="primary_payment_type",
            text_auto=".2s",
            color_discrete_sequence=CHART_COLORWAY,
        )
        fig_pay.update_layout(showlegend=False, xaxis_title="Payment Method", yaxis_title="Revenue (R$)")
        st.plotly_chart(style_plotly_fig(fig_pay, theme, "Revenue by Payment Method", height=350), width="stretch")

    # Category Treemap & Top Selling Products
    c3, c4 = st.columns([1.1, 1])
    with c3:
        cat_rev = (
            valid_items.groupby("category_english", as_index=False)
            .agg(revenue=("price", "sum"), units=("product_id", "count"))
            .sort_values("revenue", ascending=False)
            .head(15)
        )
        fig_tree = px.treemap(
            cat_rev,
            path=["category_english"],
            values="revenue",
            color="units",
            color_continuous_scale=[[0, "#4f46e5"], [0.5, "#3b82f6"], [1, "#22d3ee"]],
        )
        fig_tree.update_traces(textinfo="label+value", hovertemplate="<b>%{label}</b><br>Revenue: R$ %{value:,.2f}<br>Units: %{color:,}<extra></extra>")
        st.plotly_chart(style_plotly_fig(fig_tree, theme, "Category Revenue Treemap (Top 15)", height=380), width="stretch")

    with c4:
        top_prod = (
            valid_items.groupby(["product_id", "category_english"], as_index=False)
            .agg(units=("product_id", "count"), revenue=("price", "sum"), avg_price=("price", "mean"))
            .sort_values("revenue", ascending=False)
            .head(10)
        )
        fig_top = px.bar(
            top_prod.sort_values("revenue"),
            x="revenue",
            y="product_id",
            orientation="h",
            color="category_english",
            color_discrete_sequence=CHART_COLORWAY,
        )
        fig_top.update_layout(xaxis_title="Revenue (R$)", yaxis_title="Product ID", legend_title="Category")
        st.plotly_chart(style_plotly_fig(fig_top, theme, "Top 10 Selling Products by Revenue", height=380), width="stretch")

    # Installments vs Order Value
    render_section_header("Payment Method Economics", "💳")
    pay_disp = pay.copy()
    pay_disp["share_pct"] = (100.0 * pay_disp["revenue"] / max(1e-6, pay_disp["revenue"].sum())).round(2)
    pay_disp["avg_installments"] = pay_disp["avg_installments"].round(2)
    pay_disp["avg_order_value"] = (pay_disp["revenue"] / pay_disp["orders"].clip(lower=1)).round(2)
    pay_disp.columns = ["Payment Method", "Revenue (R$)", "Orders", "Avg Installments", "Revenue Share (%)", "Avg Order Value (R$)"]
    st.dataframe(pay_disp, width="stretch", hide_index=True)
