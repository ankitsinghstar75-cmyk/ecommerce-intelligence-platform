"""Modern 3D-inspired SaaS UI theme system (Dark & Light) for Streamlit + Plotly."""

from __future__ import annotations

import html
from typing import Dict

import plotly.graph_objects as go
import streamlit as st

DARK_THEME = {
    "name": "dark",
    "bg_main": "radial-gradient(circle at 12% 10%, rgba(59,130,246,0.16), transparent 36%), radial-gradient(circle at 88% 12%, rgba(168,85,247,0.16), transparent 38%), radial-gradient(circle at 50% 90%, rgba(34,211,238,0.10), transparent 42%), #070b18",
    "sidebar_bg": "linear-gradient(180deg, #0b1124 0%, #070b18 100%)",
    "card_bg": "linear-gradient(145deg, rgba(19, 30, 58, 0.86), rgba(11, 18, 38, 0.90))",
    "card_border": "rgba(99, 102, 241, 0.28)",
    "card_shadow": "0 14px 34px rgba(2, 6, 23, 0.55), inset 0 1px 0 rgba(255, 255, 255, 0.08)",
    "card_shadow_hover": "0 20px 44px rgba(34, 211, 238, 0.18), 0 0 0 1px rgba(34, 211, 238, 0.45), inset 0 1px 0 rgba(255,255,255,0.16)",
    "text_primary": "#f1f5f9",
    "text_secondary": "#94a3b8",
    "text_muted": "#64748b",
    "accent_cyan": "#22d3ee",
    "accent_blue": "#3b82f6",
    "accent_purple": "#a855f7",
    "accent_indigo": "#6366f1",
    "grid_color": "rgba(148, 163, 184, 0.13)",
    "plotly_template": "plotly_dark",
    "plotly_bg": "rgba(0,0,0,0)",
    "surface_subtle": "rgba(15, 23, 42, 0.65)",
    "divider": "rgba(148, 163, 184, 0.16)",
}

LIGHT_THEME = {
    "name": "light",
    "bg_main": "radial-gradient(circle at 12% 10%, rgba(59,130,246,0.10), transparent 36%), radial-gradient(circle at 88% 12%, rgba(168,85,247,0.10), transparent 38%), #f3f6fc",
    "sidebar_bg": "linear-gradient(180deg, #ffffff 0%, #eef2ff 100%)",
    "card_bg": "linear-gradient(145deg, rgba(255, 255, 255, 0.96), rgba(244, 247, 255, 0.94))",
    "card_border": "rgba(99, 102, 241, 0.22)",
    "card_shadow": "0 12px 28px rgba(15, 23, 42, 0.08), inset 0 1px 0 rgba(255, 255, 255, 0.95)",
    "card_shadow_hover": "0 18px 36px rgba(59, 130, 246, 0.16), 0 0 0 1px rgba(99, 102, 241, 0.45)",
    "text_primary": "#0f172a",
    "text_secondary": "#475569",
    "text_muted": "#64748b",
    "accent_cyan": "#0891b2",
    "accent_blue": "#2563eb",
    "accent_purple": "#7c3aed",
    "accent_indigo": "#4f46e5",
    "grid_color": "rgba(15, 23, 42, 0.08)",
    "plotly_template": "plotly_white",
    "plotly_bg": "rgba(0,0,0,0)",
    "surface_subtle": "rgba(255, 255, 255, 0.85)",
    "divider": "rgba(15, 23, 42, 0.10)",
}


def get_theme(mode: str) -> Dict[str, str]:
    """Return palette tokens for 'dark' or 'light' mode."""
    return LIGHT_THEME if mode == "light" else DARK_THEME


def inject_custom_css(theme: Dict[str, str]) -> None:
    """Inject modern glassmorphic 3D-inspired SaaS CSS with smooth transitions."""
    css = f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');

    html, body, [class*="css"] {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }}

    .stApp {{
        background: {theme['bg_main']};
        color: {theme['text_primary']};
    }}

    section[data-testid="stSidebar"] {{
        background: {theme['sidebar_bg']};
        border-right: 1px solid {theme['divider']};
    }}

    section[data-testid="stSidebar"] * {{
        color: {theme['text_primary']};
    }}

    .block-container {{
        padding-top: 1.4rem;
        padding-bottom: 2.2rem;
        max-width: 1420px;
    }}

    @keyframes fadeSlideUp {{
        from {{ opacity: 0; transform: translateY(10px); }}
        to {{ opacity: 1; transform: translateY(0); }}
    }}

    @keyframes pulseGlow {{
        0%, 100% {{ box-shadow: 0 0 0 0 rgba(34, 211, 238, 0.35); }}
        50% {{ box-shadow: 0 0 18px 2px rgba(168, 85, 247, 0.30); }}
    }}

    .hero-banner {{
        background: {theme['card_bg']};
        border: 1px solid {theme['card_border']};
        border-radius: 20px;
        padding: 1.45rem 1.8rem;
        margin-bottom: 1.2rem;
        box-shadow: {theme['card_shadow']};
        position: relative;
        overflow: hidden;
        animation: fadeSlideUp 0.45s ease-out;
    }}

    .hero-banner::before {{
        content: "";
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 3px;
        background: linear-gradient(90deg, {theme['accent_cyan']}, {theme['accent_blue']}, {theme['accent_purple']});
    }}

    .hero-title {{
        font-family: 'Space Grotesk', 'Inter', sans-serif;
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        margin: 0;
        background: linear-gradient(90deg, {theme['accent_cyan']}, {theme['accent_blue']}, {theme['accent_purple']});
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }}

    .hero-subtitle {{
        color: {theme['text_secondary']};
        font-size: 0.94rem;
        margin-top: 0.3rem;
        margin-bottom: 0;
    }}

    .kpi-grid {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
        gap: 1rem;
        margin-bottom: 1.2rem;
    }}

    .kpi-card {{
        background: {theme['card_bg']};
        border: 1px solid {theme['card_border']};
        border-radius: 18px;
        padding: 1.15rem 1.25rem;
        box-shadow: {theme['card_shadow']};
        transition: transform 0.22s ease, box-shadow 0.22s ease, border-color 0.22s ease;
        position: relative;
        overflow: hidden;
        animation: fadeSlideUp 0.45s ease-out;
    }}

    .kpi-card:hover {{
        transform: translateY(-4px) scale(1.01);
        box-shadow: {theme['card_shadow_hover']};
    }}

    .kpi-card-accent {{
        position: absolute;
        top: 0;
        left: 0;
        width: 100%;
        height: 3px;
        background: linear-gradient(90deg, {theme['accent_cyan']}, {theme['accent_purple']});
        opacity: 0.9;
    }}

    .kpi-top {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 0.45rem;
    }}

    .kpi-label {{
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: {theme['text_secondary']};
    }}

    .kpi-icon {{
        font-size: 1.1rem;
        width: 32px;
        height: 32px;
        border-radius: 10px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        background: linear-gradient(135deg, rgba(34,211,238,0.18), rgba(168,85,247,0.18));
        border: 1px solid rgba(99,102,241,0.32);
    }}

    .kpi-value {{
        font-family: 'Space Grotesk', 'Inter', sans-serif;
        font-size: 1.72rem;
        font-weight: 700;
        color: {theme['text_primary']};
        line-height: 1.15;
    }}

    .kpi-delta {{
        font-size: 0.78rem;
        color: {theme['text_secondary']};
        margin-top: 0.38rem;
    }}

    .kpi-delta .pos {{ color: #10b981; font-weight: 600; }}
    .kpi-delta .warn {{ color: #f59e0b; font-weight: 600; }}
    .kpi-delta .neg {{ color: #f43f5e; font-weight: 600; }}

    .glass-panel {{
        background: {theme['card_bg']};
        border: 1px solid {theme['card_border']};
        border-radius: 18px;
        padding: 1.15rem 1.3rem;
        box-shadow: {theme['card_shadow']};
        margin-bottom: 1rem;
        animation: fadeSlideUp 0.45s ease-out;
    }}

    .section-header {{
        font-family: 'Space Grotesk', 'Inter', sans-serif;
        font-size: 1.08rem;
        font-weight: 600;
        color: {theme['text_primary']};
        margin: 0.3rem 0 0.7rem 0;
        display: flex;
        align-items: center;
        gap: 0.45rem;
    }}

    .badge-synthetic {{
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        background: rgba(245, 158, 11, 0.16);
        color: #f59e0b;
        border: 1px solid rgba(245, 158, 11, 0.42);
        padding: 0.24rem 0.7rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        text-transform: uppercase;
    }}

    .badge-real {{
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        background: rgba(16, 185, 129, 0.15);
        color: #10b981;
        border: 1px solid rgba(16, 185, 129, 0.40);
        padding: 0.24rem 0.7rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        text-transform: uppercase;
    }}

    .rec-card {{
        background: {theme['card_bg']};
        border: 1px solid {theme['card_border']};
        border-left: 4px solid {theme['accent_cyan']};
        border-radius: 14px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.85rem;
        box-shadow: {theme['card_shadow']};
        transition: transform 0.2s ease;
    }}

    .rec-card:hover {{
        transform: translateX(3px);
    }}

    .priority-high {{
        color: #f43f5e;
        background: rgba(244,63,94,0.14);
        border: 1px solid rgba(244,63,94,0.35);
        padding: 0.12rem 0.5rem;
        border-radius: 999px;
        font-size: 0.7rem;
        font-weight: 700;
    }}

    .priority-medium {{
        color: #f59e0b;
        background: rgba(245,158,11,0.14);
        border: 1px solid rgba(245,158,11,0.35);
        padding: 0.12rem 0.5rem;
        border-radius: 999px;
        font-size: 0.7rem;
        font-weight: 700;
    }}

    .stTabs [data-baseweb="tab-list"] {{
        gap: 0.4rem;
        background: transparent;
    }}

    .stTabs [data-baseweb="tab"] {{
        border-radius: 10px;
        padding: 0.4rem 0.9rem;
        font-weight: 600;
        font-size: 0.86rem;
    }}

    div[data-testid="stPlotlyChart"] {{
        background: {theme['card_bg']};
        border: 1px solid {theme['card_border']};
        border-radius: 18px;
        padding: 0.5rem 0.65rem 0.2rem 0.65rem;
        box-shadow: {theme['card_shadow']};
        transition: box-shadow 0.22s ease;
    }}

    div[data-testid="stPlotlyChart"]:hover {{
        box-shadow: {theme['card_shadow_hover']};
    }}

    div[data-testid="stDataFrame"] {{
        border-radius: 14px;
        overflow: hidden;
        border: 1px solid {theme['card_border']};
    }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


def render_hero(title: str, subtitle: str, is_synthetic: bool) -> None:
    """Render page hero banner with explicit data-provenance badge."""
    badge = (
        '<span class="badge-synthetic">● Synthetic Demo Data</span>'
        if is_synthetic
        else '<span class="badge-real">● Real Olist Dataset</span>'
    )
    safe_title = html.escape(title)
    safe_sub = html.escape(subtitle)
    st.markdown(
        f"""
        <div class="hero-banner">
            <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:1rem; flex-wrap:wrap;">
                <div>
                    <h1 class="hero-title">{safe_title}</h1>
                    <p class="hero-subtitle">{safe_sub}</p>
                </div>
                <div style="margin-top:0.25rem;">{badge}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_cards(cards: list[dict]) -> None:
    """Render responsive glassmorphic 3D-inspired KPI cards."""
    items_html = []
    for c in cards:
        delta_cls = c.get("delta_class", "")
        delta_text = html.escape(str(c.get("delta", "")))
        delta_html = f'<span class="{delta_cls}">{delta_text}</span>' if delta_text else ""
        items_html.append(
            f"""
            <div class="kpi-card">
                <div class="kpi-card-accent"></div>
                <div class="kpi-top">
                    <span class="kpi-label">{html.escape(c['label'])}</span>
                    <span class="kpi-icon">{c.get('icon', '📊')}</span>
                </div>
                <div class="kpi-value">{html.escape(c['value'])}</div>
                <div class="kpi-delta">{delta_html}</div>
            </div>
            """
        )
    st.markdown(f'<div class="kpi-grid">{"".join(items_html)}</div>', unsafe_allow_html=True)


def render_section_header(text: str, icon: str = "◆") -> None:
    st.markdown(
        f'<div class="section-header"><span style="color:#22d3ee;">{icon}</span> {html.escape(text)}</div>',
        unsafe_allow_html=True,
    )


def style_plotly_fig(fig: go.Figure, theme: Dict[str, str], title: str = "", height: int = 380) -> go.Figure:
    """Apply consistent SaaS typography, transparent glass background, and clean margins."""
    fig.update_layout(
        template=theme["plotly_template"],
        title=dict(text=title, font=dict(size=15, family="Space Grotesk, Inter, sans-serif", color=theme["text_primary"]), x=0.02, y=0.96) if title else None,
        paper_bgcolor=theme["plotly_bg"],
        plot_bgcolor=theme["plotly_bg"],
        font=dict(family="Inter, sans-serif", color=theme["text_primary"], size=12),
        height=height,
        margin=dict(l=22, r=20, t=48 if title else 24, b=28),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11),
        ),
        hoverlabel=dict(
            bgcolor="#0f172a" if theme["name"] == "dark" else "#ffffff",
            font_color="#f1f5f9" if theme["name"] == "dark" else "#0f172a",
            bordercolor="#22d3ee",
        ),
    )
    fig.update_xaxes(gridcolor=theme["grid_color"], zeroline=False)
    fig.update_yaxes(gridcolor=theme["grid_color"], zeroline=False)
    return fig
