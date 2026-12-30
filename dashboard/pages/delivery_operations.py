"""Page 5: Delivery & Operations dashboard view."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.theme import render_hero, render_kpi_cards, render_section_header, style_plotly_fig
from src.config import CHART_COLORWAY


def render_delivery_operations(
    orders_filtered: pd.DataFrame,
    metadata: Dict[str, Any],
    theme: Dict[str, str],
) -> None:
    render_hero(
        "Delivery & Operations",
        "Fulfillment SLAs, late-delivery diagnostics, order status funnel, and regional carrier performance.",
        is_synthetic=bool(metadata.get("is_synthetic", True)),
    )

    if orders_filtered.empty:
        st.warning("No orders match the current filter selection.")
        return

    delivered = orders_filtered[
        (orders_filtered["order_status"] == "delivered")
        & orders_filtered["delivery_days"].notna()
    ].copy()

    total_orders = len(orders_filtered)
    delivered_pct = 100.0 * (orders_filtered["order_status"] == "delivered").mean()
    avg_days = float(delivered["delivery_days"].mean()) if not delivered.empty else 0.0
    avg_est = float(delivered["estimated_days"].mean()) if not delivered.empty else 0.0
    late_orders = int(delivered["is_late_delivery"].sum()) if not delivered.empty else 0
    late_pct = 100.0 * late_orders / max(1, len(delivered))
    avg_delay = float(delivered[delivered["is_late_delivery"]]["delivery_delay_days"].mean()) if late_orders > 0 else 0.0

    render_kpi_cards(
        [
            {"label": "Avg Delivery Time", "value": f"{avg_days:.1f} days", "delta": f"Avg ETA: {avg_est:.1f} days", "delta_class": "pos" if avg_days <= avg_est else "warn", "icon": "🚚"},
            {"label": "Late Delivery Rate", "value": f"{late_pct:.1f}%", "delta": f"{late_orders:,} late orders", "delta_class": "neg" if late_pct > 12 else "warn", "icon": "⏱️"},
            {"label": "Avg Late Overrun", "value": f"{avg_delay:.1f} days", "delta": "Among delayed orders", "icon": "⚠️"},
            {"label": "Fulfillment Rate", "value": f"{delivered_pct:.1f}%", "delta": f"{total_orders:,} total orders", "delta_class": "pos", "icon": "✅"},
        ]
    )

    # Order Status Breakdown & Actual vs Estimated by Region
    c1, c2 = st.columns([1, 1.3])
    with c1:
        status_df = (
            orders_filtered.groupby("order_status", as_index=False)
            .agg(orders=("order_id", "nunique"))
            .sort_values("orders", ascending=False)
        )
        fig_stat = px.pie(
            status_df,
            names="order_status",
            values="orders",
            hole=0.56,
            color_discrete_sequence=CHART_COLORWAY,
        )
        fig_stat.update_traces(textinfo="percent+label", hovertemplate="<b>%{label}</b><br>%{value:,} orders (%{percent})<extra></extra>")
        fig_stat.update_layout(showlegend=False)
        st.plotly_chart(style_plotly_fig(fig_stat, theme, "Order Status Distribution", height=370), width="stretch")

    with c2:
        if not delivered.empty:
            reg = (
                delivered.groupby("region", as_index=False)
                .agg(
                    avg_actual=("delivery_days", "mean"),
                    avg_estimated=("estimated_days", "mean"),
                    late_pct=("is_late_delivery", lambda s: 100.0 * s.mean()),
                    orders=("order_id", "nunique"),
                )
                .sort_values("avg_actual", ascending=False)
            )
            fig_reg = go.Figure()
            fig_reg.add_trace(
                go.Bar(name="Actual Avg Days", x=reg["region"], y=reg["avg_actual"], marker_color="#22d3ee")
            )
            fig_reg.add_trace(
                go.Bar(name="Estimated ETA Days", x=reg["region"], y=reg["avg_estimated"], marker_color="#6366f1")
            )
            fig_reg.update_layout(barmode="group", yaxis_title="Days", xaxis_title="Region")
            st.plotly_chart(style_plotly_fig(fig_reg, theme, "Actual vs. Estimated Delivery Days by Region", height=370), width="stretch")

    # Delivery Delay Impact on Review Scores & Delivery Days Histogram
    c3, c4 = st.columns([1.15, 1])
    with c3:
        if not delivered.empty and delivered["review_score"].notna().any():
            delivered["delay_bucket"] = pd.cut(
                delivered["delivery_delay_days"],
                bins=[-999, -5, 0, 5, 10, 999],
                labels=["5+ Days Early", "On Time (0–5d Early)", "1–5 Days Late", "6–10 Days Late", "10+ Days Late"],
            )
            rev_b = (
                delivered.groupby("delay_bucket", observed=True, as_index=False)
                .agg(
                    avg_review=("review_score", "mean"),
                    orders=("order_id", "nunique"),
                )
            )
            fig_rev = px.bar(
                rev_b,
                x="delay_bucket",
                y="avg_review",
                color="avg_review",
                text_auto=".2f",
                color_continuous_scale=[[0, "#f43f5e"], [0.5, "#f59e0b"], [1, "#10b981"]],
            )
            fig_rev.update_layout(coloraxis_showscale=False, yaxis_range=[0, 5.4], yaxis_title="Avg Review Score", xaxis_title="Delivery Performance Bucket")
            st.plotly_chart(style_plotly_fig(fig_rev, theme, "Impact of Delivery Delay on Customer Rating", height=360), width="stretch")

    with c4:
        if not delivered.empty:
            hist_data = delivered["delivery_days"].clip(upper=delivered["delivery_days"].quantile(0.98))
            fig_hist = px.histogram(
                hist_data,
                nbins=32,
                color_discrete_sequence=["#8b5cf6"],
            )
            fig_hist.add_vline(x=avg_days, line_dash="dash", line_color="#22d3ee", annotation_text=f"Mean: {avg_days:.1f}d")
            fig_hist.update_layout(showlegend=False, xaxis_title="Delivery Days", yaxis_title="Orders")
            st.plotly_chart(style_plotly_fig(fig_hist, theme, "Delivery Time Distribution (98th pct cap)", height=360), width="stretch")

    # Regional & State Logistics Table
    render_section_header("State-Wise Delivery Performance Leaderboard", "🗺️")
    if not delivered.empty:
        state_ops = (
            delivered.groupby(["customer_state", "state_name", "region"], as_index=False)
            .agg(
                delivered_orders=("order_id", "nunique"),
                avg_delivery_days=("delivery_days", "mean"),
                median_days=("delivery_days", "median"),
                late_pct=("is_late_delivery", lambda s: 100.0 * s.mean()),
                avg_freight=("freight_total", "mean"),
                avg_review=("review_score", "mean"),
            )
            .sort_values("late_pct", ascending=False)
            .round(2)
        )
        state_ops.columns = ["State", "Name", "Region", "Delivered Orders", "Avg Days", "Median Days", "Late Rate (%)", "Avg Freight (R$)", "Avg Rating"]
        st.dataframe(state_ops, width="stretch", hide_index=True)
