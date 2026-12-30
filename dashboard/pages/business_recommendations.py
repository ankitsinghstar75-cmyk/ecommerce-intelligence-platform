"""Page 7: Business Recommendations & Live SQL Query Explorer."""

from __future__ import annotations

import html
from typing import Any, Dict

import pandas as pd
import streamlit as st

from dashboard.theme import render_hero, render_section_header
from src.analytics.recommendations import generate_business_recommendations
from src.analytics.sql_engine import parse_named_sql_queries, run_sql_query
from src.config import SQLITE_DB_PATH


def _render_action_cards(items: list[dict], accent_color: str) -> None:
    for item in items:
        prio = item["priority"]
        prio_cls = "priority-high" if prio == "HIGH" else "priority-medium"
        st.markdown(
            f"""
            <div class="rec-card" style="border-left-color:{accent_color};">
                <div style="display:flex; justify-content:space-between; align-items:center; gap:0.6rem; flex-wrap:wrap; margin-bottom:0.35rem;">
                    <strong style="font-size:1.0rem;">{html.escape(item['initiative'])}</strong>
                    <span class="{prio_cls}">{html.escape(prio)} PRIORITY</span>
                </div>
                <div style="font-size:0.84rem; color:#22d3ee; font-weight:600; margin-bottom:0.35rem;">
                    Expected Impact: {html.escape(item['impact'])}
                </div>
                <div style="font-size:0.89rem; opacity:0.88; line-height:1.45;">
                    {html.escape(item['action'])}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_business_recommendations(
    orders_master: pd.DataFrame,
    order_items_enriched: pd.DataFrame,
    customers_rfm: pd.DataFrame,
    metadata: Dict[str, Any],
) -> None:
    is_syn = bool(metadata.get("is_synthetic", True))
    render_hero(
        "Business Recommendations & SQL Studio",
        "Quantified strategic recommendations derived directly from your data, plus an interactive SQL query explorer.",
        is_synthetic=is_syn,
    )

    recs = generate_business_recommendations(
        orders_master, order_items_enriched, customers_rfm, is_synthetic=is_syn
    )

    render_section_header("Executive Key Findings", "💡")
    f_cols = st.columns(2)
    for idx, f_item in enumerate(recs["findings"]):
        with f_cols[idx % 2]:
            st.markdown(
                f"""
                <div class="glass-panel">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.35rem;">
                        <span class="priority-medium" style="color:#a855f7; border-color:rgba(168,85,247,0.4); background:rgba(168,85,247,0.14);">{html.escape(f_item['tag'])}</span>
                        <span style="font-weight:700; color:#22d3ee; font-size:0.86rem;">{html.escape(f_item['metric'])}</span>
                    </div>
                    <div style="font-weight:700; font-size:0.98rem; margin-bottom:0.3rem;">{html.escape(f_item['title'])}</div>
                    <div style="font-size:0.86rem; opacity:0.84; line-height:1.45;">{html.escape(f_item['detail'])}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    t_rev, t_ret, t_ops, t_sql = st.tabs(
        ["💰 Revenue Growth", "🔁 Customer Retention", "🚚 Operations", "🗄️ Live SQL Explorer"]
    )
    with t_rev:
        _render_action_cards(recs["revenue"], "#22d3ee")
    with t_ret:
        _render_action_cards(recs["retention"], "#a855f7")
    with t_ops:
        _render_action_cards(recs["operations"], "#3b82f6")

    with t_sql:
        st.caption(
            f"Run pre-built or custom read-only SQLite queries directly against `{SQLITE_DB_PATH.name}`."
        )
        try:
            named_queries = parse_named_sql_queries()
        except FileNotFoundError:
            named_queries = {}

        if named_queries:
            selected_name = st.selectbox("Select Saved Business Query", list(named_queries.keys()))
            sql_text = st.text_area("SQL Query (Read-Only)", value=named_queries[selected_name], height=210)
            if st.button("▶ Run SQL Query", type="primary"):
                q_upper = sql_text.strip().upper()
                if not (q_upper.startswith("SELECT") or q_upper.startswith("WITH") or q_upper.startswith("--")):
                    st.error("Only read-only SELECT / WITH queries are allowed in the explorer.")
                else:
                    try:
                        res_df = run_sql_query(sql_text)
                        st.success(f"Query returned {len(res_df):,} rows × {len(res_df.columns)} columns.")
                        st.dataframe(res_df, width="stretch", hide_index=True)
                    except Exception as exc:
                        st.error(f"SQL Error: {exc}")
        else:
            st.warning("No saved SQL queries found in `sql/analytics_queries.sql`.")
