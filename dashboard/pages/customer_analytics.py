"""Page 3: Customer Analytics dashboard view."""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.theme import render_hero, render_kpi_cards, render_section_header, style_plotly_fig
from src.config import BRAZIL_STATE_INFO, CHART_COLORWAY
from src.ml.customer_segmentation import SEGMENT_PROFILES, run_customer_segmentation


@st.cache_data(show_spinner=False)
def _cached_customer_segmentation(rfm_df: pd.DataFrame, n_clusters: int = 4):
    return run_customer_segmentation(rfm_df, n_clusters=n_clusters)


def render_customer_analytics(
    orders_filtered: pd.DataFrame,
    rfm_filtered: pd.DataFrame,
    metadata: Dict[str, Any],
    theme: Dict[str, str],
) -> None:
    render_hero(
        "Customer Analytics",
        "Customer segmentation, repeat-buyer retention, cohort behavior, and geographic distribution across Brazil.",
        is_synthetic=bool(metadata.get("is_synthetic", True)),
    )

    valid = orders_filtered[orders_filtered["is_valid_sale"]].copy()
    if valid.empty or rfm_filtered.empty:
        st.warning("No customer data matches the current filters.")
        return

    total_cust = len(rfm_filtered)
    repeat_cust = int(rfm_filtered["is_repeat"].sum())
    repeat_rate = 100.0 * repeat_cust / max(1, total_cust)
    avg_ltv = float(rfm_filtered["monetary"].mean())
    top_state = str(rfm_filtered["customer_state"].value_counts().index[0])

    render_kpi_cards(
        [
            {"label": "Unique Customers", "value": f"{total_cust:,}", "delta": "Across selected filters", "icon": "👥"},
            {"label": "Repeat Customers", "value": f"{repeat_cust:,}", "delta": f"{repeat_rate:.1f}% repeat rate", "delta_class": "pos" if repeat_rate >= 10 else "warn", "icon": "🔁"},
            {"label": "Average LTV", "value": f"R$ {avg_ltv:,.2f}", "delta": "Cumulative valid spend", "icon": "💎"},
            {"label": "Top Customer State", "value": top_state, "delta": BRAZIL_STATE_INFO.get(top_state, {}).get("name", top_state), "icon": "📍"},
        ]
    )

    # New vs Returning Customers Monthly + Repeat vs One-Time Revenue Share
    c1, c2 = st.columns([1.45, 1])
    with c1:
        nvr = (
            valid.groupby(["purchase_month", "customer_type"], as_index=False)
            .agg(customers=("customer_unique_id", "nunique"), revenue=("order_revenue", "sum"))
            .sort_values("purchase_month")
        )
        fig_nvr = px.bar(
            nvr,
            x="purchase_month",
            y="revenue",
            color="customer_type",
            barmode="stack",
            color_discrete_map={"New": "#3b82f6", "Returning": "#22d3ee"},
        )
        fig_nvr.update_layout(xaxis_title="Month", yaxis_title="Revenue (R$)", legend_title="Customer Type")
        st.plotly_chart(style_plotly_fig(fig_nvr, theme, "New vs. Returning Customer Revenue", height=370), width="stretch")

    with c2:
        grp = rfm_filtered.copy()
        grp["buyer_type"] = grp["is_repeat"].map({True: "Repeat (2+ Orders)", False: "One-Time (1 Order)"})
        grp_sum = grp.groupby("buyer_type", as_index=False).agg(
            customers=("customer_unique_id", "count"),
            revenue=("monetary", "sum"),
        )
        fig_rep = px.pie(
            grp_sum,
            names="buyer_type",
            values="revenue",
            hole=0.58,
            color_discrete_sequence=["#22d3ee", "#6366f1"],
        )
        fig_rep.update_traces(textinfo="percent+label", hovertemplate="<b>%{label}</b><br>R$ %{value:,.2f} (%{percent})<extra></extra>")
        fig_rep.update_layout(showlegend=False)
        st.plotly_chart(style_plotly_fig(fig_rep, theme, "Revenue Share: Repeat vs. One-Time", height=370), width="stretch")

    # RFM Quick Segmentation Preview (4 clusters)
    if len(rfm_filtered) >= 15:
        rfm_seg, seg_sum, _ = _cached_customer_segmentation(rfm_filtered, n_clusters=4)
        c3, c4 = st.columns([1.2, 1])
        with c3:
            sample = rfm_seg.sample(min(1500, len(rfm_seg)), random_state=42)
            fig_rfm = px.scatter(
                sample,
                x="recency_days",
                y="monetary",
                color="segment",
                size="frequency",
                size_max=18,
                opacity=0.72,
                color_discrete_map={k: v["color"] for k, v in SEGMENT_PROFILES.items()},
                hover_data=["customer_state", "frequency", "avg_review_score"],
            )
            fig_rfm.update_layout(xaxis_title="Recency (Days Since Last Order)", yaxis_title="Monetary Value (R$)", legend_title="Segment")
            st.plotly_chart(style_plotly_fig(fig_rfm, theme, "RFM Customer Segments (Recency vs. Monetary)", height=390), width="stretch")

        with c4:
            fig_seg_bar = px.bar(
                seg_sum,
                x="segment",
                y="total_revenue",
                color="segment",
                text_auto=".2s",
                color_discrete_map={k: v["color"] for k, v in SEGMENT_PROFILES.items()},
            )
            fig_seg_bar.update_layout(showlegend=False, xaxis_title="", yaxis_title="Total Revenue (R$)")
            st.plotly_chart(style_plotly_fig(fig_seg_bar, theme, "Revenue Contribution by Segment", height=390), width="stretch")

    # Geographic Customer Distribution (Map + State Bar)
    render_section_header("Geographic Customer Distribution (Brazil)", "🗺️")
    state_agg = (
        valid.groupby(["customer_state", "state_name", "region"], as_index=False)
        .agg(
            customers=("customer_unique_id", "nunique"),
            orders=("order_id", "nunique"),
            revenue=("order_revenue", "sum"),
        )
        .sort_values("revenue", ascending=False)
    )
    state_agg["lat"] = state_agg["customer_state"].map(lambda s: BRAZIL_STATE_INFO.get(s, {}).get("lat"))
    state_agg["lon"] = state_agg["customer_state"].map(lambda s: BRAZIL_STATE_INFO.get(s, {}).get("lon"))

    g1, g2 = st.columns([1.25, 1])
    with g1:
        map_df = state_agg.dropna(subset=["lat", "lon"])
        fig_map = px.scatter_geo(
            map_df,
            lat="lat",
            lon="lon",
            size="revenue",
            color="region",
            hover_name="state_name",
            hover_data={"customers": True, "orders": True, "revenue": ":,.0f", "lat": False, "lon": False},
            size_max=34,
            color_discrete_sequence=CHART_COLORWAY,
            scope="south america",
        )
        fig_map.update_geos(
            center=dict(lat=-14.2, lon=-52.5),
            projection_scale=2.3,
            showland=True,
            landcolor="#16213e" if theme["name"] == "dark" else "#e2e8f0",
            showcountries=True,
            countrycolor="#334155" if theme["name"] == "dark" else "#94a3b8",
            bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(style_plotly_fig(fig_map, theme, "Revenue & Customer Density Map", height=420), width="stretch")

    with g2:
        fig_st = px.bar(
            state_agg.head(12).sort_values("customers"),
            x="customers",
            y="customer_state",
            orientation="h",
            color="revenue",
            color_continuous_scale=[[0, "#6366f1"], [0.55, "#3b82f6"], [1, "#22d3ee"]],
        )
        fig_st.update_layout(xaxis_title="Unique Customers", yaxis_title="State", coloraxis_colorbar_title="Revenue")
        st.plotly_chart(style_plotly_fig(fig_st, theme, "Top 12 States by Customer Count", height=420), width="stretch")

    # Monthly Cohort Retention Heatmap
    render_section_header("Monthly Cohort Retention (%)", "📊")
    cohort_df = valid[["customer_unique_id", "purchase_month", "cohort_month"]].drop_duplicates().copy()
    cohort_df["p_period"] = pd.PeriodIndex(cohort_df["purchase_month"], freq="M")
    cohort_df["c_period"] = pd.PeriodIndex(cohort_df["cohort_month"], freq="M")
    cohort_df["cohort_index"] = (cohort_df["p_period"].astype("int64") - cohort_df["c_period"].astype("int64"))
    cohort_pivot = (
        cohort_df.groupby(["cohort_month", "cohort_index"])["customer_unique_id"]
        .nunique()
        .unstack(fill_value=0)
    )
    if not cohort_pivot.empty and 0 in cohort_pivot.columns:
        retention_pct = cohort_pivot.divide(cohort_pivot[0], axis=0).mul(100).round(1)
        retention_pct = retention_pct.iloc[-12:, :10]  # Keep readable window
        fig_coh = px.imshow(
            retention_pct,
            text_auto=".1f",
            color_continuous_scale=[[0, "#0f172a"], [0.25, "#3b82f6"], [0.6, "#8b5cf6"], [1, "#22d3ee"]],
            aspect="auto",
            labels=dict(x="Months Since First Purchase", y="Acquisition Cohort", color="Retention %"),
        )
        st.plotly_chart(style_plotly_fig(fig_coh, theme, "Cohort Retention Matrix (Last 12 Cohorts)", height=380), width="stretch")
