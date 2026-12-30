"""Automated Streamlit dashboard smoke tests using AppTest."""

from __future__ import annotations

from streamlit.testing.v1 import AppTest

from src.config import PROJECT_ROOT

APP_PATH = str(PROJECT_ROOT / "app.py")

NAV_PAGES = [
    "🏠  Executive Overview",
    "📈  Sales Analytics",
    "👥  Customer Analytics",
    "📦  Product Analytics",
    "🚚  Delivery & Operations",
    "🤖  AI & Predictive Analytics",
    "💡  Business Recommendations",
]


def test_all_dashboard_pages_render_without_exceptions():
    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()
    assert not at.exception, f"Initial load failed: {at.exception}"

    # Verify navigation radio exists and iterate every page (re-fetching handle each rerun)
    for page_label in NAV_PAGES:
        nav_radios = [r for r in at.sidebar.radio if len(r.options) == len(NAV_PAGES)]
        assert nav_radios, "Sidebar navigation radio not found"
        nav_radios[0].set_value(page_label)
        at.run()
        assert not at.exception, f"Page '{page_label}' raised exception: {at.exception}"


def test_light_theme_toggle():
    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()
    theme_radios = [r for r in at.sidebar.radio if set(r.options) == {"Dark", "Light"}]
    assert theme_radios, "Theme toggle radio not found"
    theme_radios[0].set_value("Light")
    at.run()
    assert not at.exception, f"Light theme switch raised exception: {at.exception}"
