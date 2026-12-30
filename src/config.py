"""Central configuration for the E-Commerce Sales & Customer Intelligence Platform."""

from pathlib import Path

# Project directory layout
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SQL_DIR = PROJECT_ROOT / "sql"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
ASSETS_DIR = PROJECT_ROOT / "assets"
DOCS_DIR = PROJECT_ROOT / "docs"

# Database & processed artifact paths
SQLITE_DB_PATH = PROCESSED_DATA_DIR / "ecommerce_olist.db"
CLEAN_ORDERS_PATH = PROCESSED_DATA_DIR / "orders_master.csv"
CLEAN_ITEMS_PATH = PROCESSED_DATA_DIR / "order_items_enriched.csv"
CUSTOMERS_RFM_PATH = PROCESSED_DATA_DIR / "customers_rfm.csv"
DATA_QUALITY_REPORT_PATH = PROCESSED_DATA_DIR / "data_quality_report.json"
METADATA_PATH = PROCESSED_DATA_DIR / "dataset_metadata.json"

# Expected Olist CSV files (Brazilian E-Commerce Public Dataset by Olist)
OLIST_REQUIRED_FILES = {
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "products": "olist_products_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
    "reviews": "olist_order_reviews_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}

# Core tables required to build the master analytics table
OLIST_CORE_KEYS = [
    "orders",
    "order_items",
    "customers",
    "products",
    "payments",
]

# Design System Palette (Blue / Purple / Cyan SaaS aesthetic)
PALETTE = {
    "primary_cyan": "#22d3ee",
    "electric_blue": "#3b82f6",
    "indigo": "#6366f1",
    "violet": "#8b5cf6",
    "purple": "#a855f7",
    "magenta": "#ec4899",
    "emerald": "#10b981",
    "amber": "#f59e0b",
    "rose": "#f43f5e",
    "slate": "#94a3b8",
    "dark_bg": "#070b18",
    "dark_card": "#0f172a",
    "light_bg": "#f4f7fc",
    "light_card": "#ffffff",
}

CHART_COLORWAY = [
    "#22d3ee",
    "#3b82f6",
    "#8b5cf6",
    "#a855f7",
    "#ec4899",
    "#10b981",
    "#f59e0b",
    "#6366f1",
]

# Synthetic fallback settings (clearly labeled as synthetic wherever used)
SYNTHETIC_SEED = 42
SYNTHETIC_N_CUSTOMERS = 3800
SYNTHETIC_N_ORDERS = 6200
SYNTHETIC_START_DATE = "2017-01-01"
SYNTHETIC_END_DATE = "2018-08-31"

# Brazilian state metadata (lat/lon centroids + regions for geographic analysis)
BRAZIL_STATE_INFO = {
    "AC": {"name": "Acre", "region": "North", "lat": -9.02, "lon": -70.81},
    "AL": {"name": "Alagoas", "region": "Northeast", "lat": -9.57, "lon": -36.78},
    "AP": {"name": "Amapá", "region": "North", "lat": 0.90, "lon": -52.00},
    "AM": {"name": "Amazonas", "region": "North", "lat": -3.41, "lon": -65.85},
    "BA": {"name": "Bahia", "region": "Northeast", "lat": -12.57, "lon": -41.70},
    "CE": {"name": "Ceará", "region": "Northeast", "lat": -5.49, "lon": -39.32},
    "DF": {"name": "Distrito Federal", "region": "Center-West", "lat": -15.79, "lon": -47.88},
    "ES": {"name": "Espírito Santo", "region": "Southeast", "lat": -19.18, "lon": -40.30},
    "GO": {"name": "Goiás", "region": "Center-West", "lat": -15.82, "lon": -49.83},
    "MA": {"name": "Maranhão", "region": "Northeast", "lat": -4.96, "lon": -45.27},
    "MT": {"name": "Mato Grosso", "region": "Center-West", "lat": -12.68, "lon": -56.92},
    "MS": {"name": "Mato Grosso do Sul", "region": "Center-West", "lat": -20.77, "lon": -54.78},
    "MG": {"name": "Minas Gerais", "region": "Southeast", "lat": -18.51, "lon": -44.55},
    "PA": {"name": "Pará", "region": "North", "lat": -1.99, "lon": -54.93},
    "PB": {"name": "Paraíba", "region": "Northeast", "lat": -7.23, "lon": -36.78},
    "PR": {"name": "Paraná", "region": "South", "lat": -25.25, "lon": -52.02},
    "PE": {"name": "Pernambuco", "region": "Northeast", "lat": -8.81, "lon": -36.95},
    "PI": {"name": "Piauí", "region": "Northeast", "lat": -7.71, "lon": -42.72},
    "RJ": {"name": "Rio de Janeiro", "region": "Southeast", "lat": -22.90, "lon": -43.17},
    "RN": {"name": "Rio Grande do Norte", "region": "Northeast", "lat": -5.40, "lon": -36.95},
    "RS": {"name": "Rio Grande do Sul", "region": "South", "lat": -30.03, "lon": -51.21},
    "RO": {"name": "Rondônia", "region": "North", "lat": -11.50, "lon": -63.58},
    "RR": {"name": "Roraima", "region": "North", "lat": 2.73, "lon": -62.07},
    "SC": {"name": "Santa Catarina", "region": "South", "lat": -27.24, "lon": -50.21},
    "SP": {"name": "São Paulo", "region": "Southeast", "lat": -23.55, "lon": -46.63},
    "SE": {"name": "Sergipe", "region": "Northeast", "lat": -10.57, "lon": -37.38},
    "TO": {"name": "Tocantins", "region": "North", "lat": -10.17, "lon": -48.29},
}

OLIST_KAGGLE_URL = "https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce"


def ensure_directories() -> None:
    """Ensure all required output directories exist."""
    for directory in (
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        FIGURES_DIR,
        ASSETS_DIR,
        DOCS_DIR,
        SQL_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
