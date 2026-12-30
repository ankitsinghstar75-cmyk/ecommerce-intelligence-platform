"""Page 6: AI & Predictive Analytics (Sales Forecasting + K-Means Customer Segmentation)."""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.theme import render_hero, render_kpi_cards, render_section_header, style_plotly_fig
from src.ml.customer_segmentation import SEGMENT_PROFILES, run_customer_segmentation
from src.ml.sales_forecasting import run_sales_forecasting


@st.cache_data(show_spinner=False)
def _cached_forecast(orders_df: pd.DataFrame, horizon_weeks: int):
    return run_sales_forecasting(orders_df, horizon_weeks=horizon_weeks)


@st.cache_data(show_spinner=False)
def _cached_segmentation(rfm_df: pd.DataFrame, n_clusters: int):
    return run_customer_segmentation(rfm_df, n_clusters=n_clusters)


def render_ai_predictive(
    orders_master: pd.DataFrame,
    customers_rfm: pd.DataFrame,
    metadata: Dict[str, Any],
    theme: Dict[str, str],
) -> None:
    render_hero(
        "AI & Predictive Analytics",
        "Evaluated machine learning models: time-series revenue forecasting and RFM K-Means clustering.",
        is_synthetic=bool(metadata.get("is_synthetic", True)),
    )

    tab_fc, tab_seg = st.tabs(["📈 Sales Forecasting (ML)", "🧬 Customer Segmentation (K-Means RFM)"])

    # ------------------------------------------------------------------
    # TAB 1: SALES FORECASTING
    # ------------------------------------------------------------------
    with tab_fc:
        col_ctrl1, col_ctrl2 = st.columns([1, 2])
        with col_ctrl1:
            horizon = st.slider("Forecast Horizon (Weeks Ahead)", min_value=4, max_value=16, value=8, step=2)
        with col_ctrl2:
            st.info(
                "Models are evaluated strictly with a **chronological train/test split** (no random leakage). "
                "We benchmark Ridge Regression, Random Forest, and Gradient Boosting against a Naive 4-Week Moving Average baseline."
            )

        try:
            fc = _cached_forecast(orders_master, horizon_weeks=horizon)
        except ValueError as exc:
            st.error(f"Forecasting unavailable: {exc}")
            fc = None

        if fc is not None:
            metrics_df = fc["metrics"]
            best_row = metrics_df.iloc[0]
            imp = fc["rmse_improvement_vs_baseline_pct"]
            render_kpi_cards(
                [
                    {"label": "Best Model (RMSE)", "value": str(fc["best_model_name"]), "delta": f"Test split from {fc['test_start_date']}", "delta_class": "pos", "icon": "🤖"},
                    {"label": "Best Test RMSE", "value": f"R$ {best_row['rmse']:,.0f}", "delta": f"{'▼' if imp >= 0 else '▲'} {abs(imp):.1f}% vs baseline", "delta_class": "pos" if imp >= 0 else "warn", "icon": "🎯"},
                    {"label": "Best Test MAE", "value": f"R$ {best_row['mae']:,.0f}", "delta": "Mean absolute weekly error", "icon": "📏"},
                    {"label": "Best Test MAPE", "value": f"{best_row['mape_pct']:.1f}%", "delta": "Mean abs % error (lower is better)", "icon": "📊"},
                ]
            )

            # Actual vs Predicted (Test Window)
            comp = fc["test_comparison"]
            fig_eval = go.Figure()
            fig_eval.add_trace(
                go.Scatter(x=comp["ds"], y=comp["actual"], name="Actual Revenue", mode="lines+markers", line=dict(color="#f1f5f9" if theme["name"] == "dark" else "#0f172a", width=3))
            )
            palette_map = {
                "Baseline (4-Wk MA)": "#94a3b8",
                "Ridge Regression": "#22d3ee",
                "Random Forest": "#3b82f6",
                "Gradient Boosting": "#a855f7",
            }
            for col in comp.columns:
                if col in ("ds", "actual"):
                    continue
                fig_eval.add_trace(
                    go.Scatter(
                        x=comp["ds"],
                        y=comp[col],
                        name=col,
                        mode="lines+markers",
                        line=dict(color=palette_map.get(col, "#22d3ee"), width=2.2, dash="dash" if "Baseline" in col else "solid"),
                    )
                )
            fig_eval.update_layout(xaxis_title="Week", yaxis_title="Weekly Revenue (R$)")
            st.plotly_chart(style_plotly_fig(fig_eval, theme, "Model Evaluation: Actual vs. Predicted Weekly Revenue (Holdout Test Set)", height=400), width="stretch")

            # Historical + Future Forecast with 80% uncertainty band
            hist = fc["history"]
            fut = fc["future_forecast"]
            fig_fut = go.Figure()
            fig_fut.add_trace(
                go.Scatter(x=hist["ds"], y=hist["y"], name="Historical Weekly Revenue", mode="lines", line=dict(color="#3b82f6", width=2.3))
            )
            fig_fut.add_trace(
                go.Scatter(
                    x=list(fut["ds"]) + list(fut["ds"][::-1]),
                    y=list(fut["upper_80"]) + list(fut["lower_80"][::-1]),
                    fill="toself",
                    fillcolor="rgba(34, 211, 238, 0.16)",
                    line=dict(color="rgba(0,0,0,0)"),
                    name="80% Prediction Band",
                    hoverinfo="skip",
                )
            )
            fig_fut.add_trace(
                go.Scatter(
                    x=fut["ds"],
                    y=fut["forecast"],
                    name=f"Forecast ({fc['forecast_model_name']})",
                    mode="lines+markers",
                    line=dict(color="#22d3ee", width=2.8, dash="dot"),
                    marker=dict(size=7, color="#a855f7"),
                )
            )
            fig_fut.update_layout(xaxis_title="Week", yaxis_title="Weekly Revenue (R$)")
            st.plotly_chart(style_plotly_fig(fig_fut, theme, f"{horizon}-Week Forward Revenue Forecast ({fc['forecast_model_name']})", height=390), width="stretch")

            c_m, c_f = st.columns([1, 1])
            with c_m:
                render_section_header("Model Performance Comparison", "⚖️")
                m_disp = metrics_df.copy()
                m_disp.columns = ["Model", "MAE (R$)", "RMSE (R$)", "MAPE (%)"]
                st.dataframe(m_disp, width="stretch", hide_index=True)
                st.caption(
                    "Note: Never trust a forecasting model blindly—check whether ML outperforms the simple "
                    "4-Week Moving Average baseline on holdout RMSE/MAPE."
                )
            with c_f:
                render_section_header("Forecast Schedule", "📅")
                f_disp = fut.copy()
                f_disp["ds"] = f_disp["ds"].dt.strftime("%Y-%m-%d")
                f_disp.columns = ["Week Ending", "Forecast (R$)", "Lower 80% (R$)", "Upper 80% (R$)"]
                st.dataframe(f_disp, width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # TAB 2: CUSTOMER SEGMENTATION
    # ------------------------------------------------------------------
    with tab_seg:
        n_clusters = st.slider("Number of K-Means Customer Segments (k)", min_value=2, max_value=5, value=4, step=1)
        try:
            rfm_seg, seg_summary, eval_info = _cached_segmentation(customers_rfm, n_clusters=n_clusters)
        except ValueError as exc:
            st.error(f"Segmentation unavailable: {exc}")
            return

        top_seg = seg_summary.iloc[0]
        render_kpi_cards(
            [
                {"label": "Customers Clustered", "value": f"{len(rfm_seg):,}", "delta": "Log-scaled RFM features", "icon": "👥"},
                {"label": "Silhouette Score", "value": f"{eval_info['selected_silhouette']:.3f}", "delta": "Range -1 to 1 (higher better)", "delta_class": "pos" if eval_info["selected_silhouette"] >= 0.25 else "warn", "icon": "📐"},
                {"label": "Top Revenue Segment", "value": str(top_seg["segment"]), "delta": f"{top_seg['revenue_share_pct']:.1f}% of revenue", "delta_class": "pos", "icon": "🏆"},
                {"label": "Inertia (WCSS)", "value": f"{eval_info['selected_inertia']:,.0f}", "delta": f"k = {n_clusters} clusters", "icon": "⚡"},
            ]
        )
        st.caption(eval_info["note"])

        # Interactive 3D RFM Cluster Space + Elbow/Silhouette chart
        c3d, cel = st.columns([1.35, 1])
        with c3d:
            sample = rfm_seg.sample(min(1400, len(rfm_seg)), random_state=42)
            fig_3d = px.scatter_3d(
                sample,
                x="recency_days",
                y="frequency",
                z="monetary",
                color="segment",
                opacity=0.78,
                color_discrete_map={k: v["color"] for k, v in SEGMENT_PROFILES.items()},
                hover_data=["customer_state", "rfm_score", "avg_review_score"],
            )
            fig_3d.update_traces(marker=dict(size=4))
            fig_3d.update_layout(
                scene=dict(
                    xaxis_title="Recency (Days)",
                    yaxis_title="Frequency (Orders)",
                    zaxis_title="Monetary (R$)",
                    bgcolor="rgba(0,0,0,0)",
                ),
            )
            st.plotly_chart(style_plotly_fig(fig_3d, theme, "Interactive 3D RFM Customer Clusters", height=440), width="stretch")

        with cel:
            k_df = eval_info["k_evaluation"]
            fig_k = go.Figure()
            fig_k.add_trace(
                go.Scatter(x=k_df["k"], y=k_df["inertia"], name="Inertia (Elbow)", mode="lines+markers", line=dict(color="#3b82f6", width=2.5))
            )
            fig_k.add_trace(
                go.Scatter(x=k_df["k"], y=k_df["silhouette_score"], name="Silhouette Score", yaxis="y2", mode="lines+markers", line=dict(color="#22d3ee", width=2.5))
            )
            fig_k.update_layout(
                xaxis_title="Number of Clusters (k)",
                yaxis=dict(title="Inertia (WCSS)"),
                yaxis2=dict(title="Silhouette Score", overlaying="y", side="right", showgrid=False),
            )
            st.plotly_chart(style_plotly_fig(fig_k, theme, "Optimal k Diagnostics: Elbow & Silhouette", height=440), width="stretch")

        render_section_header("Segment Profiles & Recommended Actions", "🎯")
        disp = seg_summary[["segment", "customers", "customer_share_pct", "avg_recency_days", "avg_frequency", "avg_monetary", "revenue_share_pct", "action_plan"]].round(2)
        disp.columns = ["Segment", "Customers", "Cust Share (%)", "Avg Recency (d)", "Avg Frequency", "Avg Monetary (R$)", "Rev Share (%)", "Recommended Action"]
        st.dataframe(disp, width="stretch", hide_index=True)
