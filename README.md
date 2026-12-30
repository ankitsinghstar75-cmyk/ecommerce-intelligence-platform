# E-Commerce Sales & Customer Intelligence Platform

An end-to-end, industry-style Data Analyst & Business Intelligence portfolio project built with **Python, SQL (SQLite), Pandas, Scikit-learn, Plotly, Matplotlib, Seaborn, and Streamlit**.

It analyzes multi-table e-commerce transactions modeled on the **Brazilian E-Commerce Public Dataset by Olist**, runs an automated fingerprint-cached ETL pipeline, builds an indexed SQLite data warehouse with 12 documented SQL queries, trains and honestly evaluates two practical Machine Learning models, and serves everything through a **7-page modern SaaS-inspired interactive dashboard** (Dark & Light themes).

> **Data Honesty & Provenance Notice:** When the real Olist CSV files are placed in `data/raw/` (or uploaded via the sidebar), the platform automatically detects and analyzes them with a green **Real Olist Dataset** badge. When those CSVs are absent (for example, on a fresh Streamlit Cloud deployment), the platform runs a deterministic synthetic generator matching Olist's exact schema and prominently labels every view as **Synthetic Demo Data**—real-world findings are never fabricated.

---

## Table of Contents
1. [Project Overview & Key Features](#project-overview--key-features)
2. [Problem Statement & Objectives](#problem-statement--objectives)
3. [Technology Stack](#technology-stack)
4. [System Architecture](#system-architecture)
5. [Project Structure](#project-structure)
6. [Dataset Setup (Olist Kaggle Dataset)](#dataset-setup-olist-kaggle-dataset)
7. [Installation & Quick Start](#installation--quick-start)
8. [Dashboard Pages & Screenshots](#dashboard-pages--screenshots)
9. [SQL Analytics & Machine Learning](#sql-analytics--machine-learning)
10. [Testing & Quality Assurance](#testing--quality-assurance)
11. [Deploy to Streamlit Cloud](#deploy-to-streamlit-cloud)
12. [Security & Privacy](#security--privacy)
13. [Future Improvements](#future-improvements)

---

## Project Overview & Key Features
- **Automated ETL & Smart Caching (`src/data_processing/`)**: Missing-value detection, duplicate removal, type casting, IQR outlier audits, vectorized feature engineering, and SHA-256 input fingerprinting that skips redundant rebuilds when raw files are unchanged (`37×` faster repeat runs).
- **SQL Analytics Warehouse (`sql/analytics_queries.sql`)**: Indexed SQLite database containing normalized cleaned tables plus pre-joined analytical fact tables (`orders_master`, `order_items_enriched`, `customers_rfm`) and 12 documented business queries.
- **Exploratory Data Analysis (`src/analytics/eda.py`)**: Univariate, bivariate, and correlation analyses with publication-ready Matplotlib, Seaborn, and Plotly charts.
- **Machine Learning (`src/ml/`)**:
  - *Weekly Sales Forecasting* benchmarked chronologically against a Naive 4-Week Moving Average baseline using Ridge Regression, Random Forest, and Gradient Boosting.
  - *RFM Customer Segmentation* with tie-safe quartile scoring, `log1p` scaling, K-Means clustering, Elbow & Silhouette evaluation, and interactive 3D visualization.
- **7-Page SaaS Dashboard (`app.py`, `dashboard/`)**: Blue/purple/cyan glassmorphic UI, Dark & Light theme switcher, global Date/Region/Order Status filters, sidebar CSV uploader with allowlisted Olist filenames, and a built-in read-only **Live SQL Studio**.
- **Dynamic Business Recommendations (`src/analytics/recommendations.py`)**: Actionable Revenue, Retention, and Operations initiatives computed dynamically from whichever dataset is active.

## Problem Statement & Objectives
Growing e-commerce marketplaces generate fragmented operational data across orders, line items, payments, reviews, customers, and sellers. This platform unifies those tables to answer core business questions:
- Which categories and SKUs drive sustainable revenue versus long-tail drag?
- What is the true repeat-customer rate and lifetime value (LTV) across regions?
- How strongly do late deliveries impact customer review scores?
- Can ML models beat a simple baseline for near-term weekly revenue forecasting?

## Technology Stack
| Layer | Tools |
|---|---|
| Core & Data Processing | Python 3.11+, Pandas, NumPy, SciPy |
| Database & SQL | SQLite3 (built-in), DuckDB-compatible analytical patterns |
| Visualization | Plotly, Matplotlib, Seaborn |
| Machine Learning | Scikit-learn (`Ridge`, `RandomForestRegressor`, `GradientBoostingRegressor`, `KMeans`, `StandardScaler`, `silhouette_score`) |
| Web Dashboard | Streamlit (custom glassmorphic CSS, Dark & Light themes, `@st.cache_data`) |
| Testing & Version Control | Pytest, Streamlit `AppTest`, Git & GitHub |

## System Architecture
```text
data/raw/*.csv  (Real Olist CSVs or clearly labeled Synthetic Demo Fallback)
        │
        ▼
src/data_processing/loader.py     ──► File discovery & safe fallback guardrails
src/data_processing/cleaner.py    ──► Deduplication, casting, IQR outliers, feature engineering
src/data_processing/pipeline.py   ──► Fingerprint-cached ETL → CSV marts & quality audit JSON
        │
        ▼
src/analytics/sql_engine.py       ──► Indexed SQLite database (data/processed/ecommerce_olist.db)
sql/analytics_queries.sql         ──► 12 documented SQL queries (KPIs, cohorts, ops, payments)
        │
        ├──► src/analytics/eda.py             ──► Univariate/bivariate stats + static PNG figures
        ├──► src/analytics/recommendations.py ──► Dynamic data-grounded strategic actions
        ├──► src/ml/sales_forecasting.py      ──► Chronological train/test forecasting benchmark
        └──► src/ml/customer_segmentation.py  ──► Log-scaled RFM + K-Means + Silhouette/Elbow
        │
        ▼
app.py + dashboard/pages/*.py     ──► 7-page interactive Streamlit dashboard + SQL Studio
```

## Project Structure
```text
ecommerce-intelligence-platform/
├── app.py                              # Main Streamlit entry point
├── requirements.txt                    # Open-source dependencies
├── pyproject.toml                      # Project metadata & pytest configuration
├── .gitignore                          # Excludes venv, caches, secrets & large local CSVs/DBs
├── .streamlit/config.toml              # Dark theme + secure Streamlit Cloud defaults
├── assets/                             # README screenshots & visual assets
├── data/
│   ├── raw/                            # Place Kaggle Olist CSV files here
│   └── processed/                      # Cleaned CSV marts, SQLite DB & metadata JSON
├── docs/
│   └── INTERVIEW_GUIDE.md              # Placement interview prep & Q&A walkthrough
├── notebooks/
│   └── 01_eda_walkthrough.ipynb        # Interactive end-to-end analysis notebook
├── reports/figures/                    # Generated Matplotlib/Seaborn EDA charts
├── sql/
│   ├── analytics_queries.sql           # 12 named business SQL queries
│   └── README.md                       # Table schema & query documentation
├── src/
│   ├── config.py                       # Paths, palette, Brazil state metadata
│   ├── data_processing/                # loader.py, cleaner.py, pipeline.py, synthetic_generator.py
│   ├── analytics/                      # sql_engine.py, eda.py, recommendations.py
│   └── ml/                             # sales_forecasting.py, customer_segmentation.py
├── dashboard/
│   ├── theme.py                        # Dark/Light CSS design system & Plotly helpers
│   └── pages/                          # 7 modular dashboard page renderers
└── tests/
    ├── test_pipeline.py                # ETL, caching, real-CSV upload & validation tests
    ├── test_analytics_ml.py            # SQL, EDA, forecasting & clustering tests
    └── test_dashboard.py               # Automated Streamlit AppTest smoke suite
```

## Dataset Setup (Olist Kaggle Dataset)
1. Download the **Brazilian E-Commerce Public Dataset by Olist** from Kaggle:  
   https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce
2. Unzip and place the CSV files inside `data/raw/`:
   - `olist_orders_dataset.csv` *(core)*
   - `olist_order_items_dataset.csv` *(core)*
   - `olist_customers_dataset.csv` *(core)*
   - `olist_products_dataset.csv` *(core)*
   - `olist_order_payments_dataset.csv` *(core)*
   - `olist_order_reviews_dataset.csv`
   - `olist_sellers_dataset.csv`
   - `olist_geolocation_dataset.csv`
   - `product_category_name_translation.csv`
3. Alternatively, upload them through the **"Dataset Setup & Upload"** expander inside the dashboard sidebar (up to 200 MB per file) and click **Rebuild Data Pipeline**.

## Installation & Quick Start
```powershell
# 1. Clone the repository
git clone https://github.com/<your-username>/ecommerce-intelligence-platform.git
cd ecommerce-intelligence-platform

# 2. Create and activate a virtual environment (Windows PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1
# macOS / Linux: source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the ETL pipeline & build the SQLite database
python -m src.data_processing.pipeline

# 5. Generate static Matplotlib/Seaborn EDA charts (optional)
python -m src.analytics.eda

# 6. Launch the interactive Streamlit dashboard
streamlit run app.py
```

The app runs locally at `http://localhost:8501`.

## Dashboard Pages & Screenshots
1. **Executive Overview** — Headline KPIs, MoM growth, dual-axis revenue/order velocity, regional share, AOV trend, monthly KPI table, and data-quality audit.
2. **Sales Analytics** — Daily sales with 7D/30D moving averages, Day × Hour order heatmap, payment method economics, category treemap, and top-selling products.
3. **Customer Analytics** — New vs. returning revenue, repeat vs. one-time split, RFM segmentation preview, interactive Brazil state map, and monthly cohort retention heatmap.
4. **Product Analytics** — Category volume/price/rating bubble matrix, Pareto 80% concentration curve, best-selling products, and long-tail underperforming SKU table.
5. **Delivery & Operations** — Avg delivery time vs. ETA, late-delivery rate, order status funnel, delay-impact on customer review scores, and state-wise SLA leaderboard.
6. **AI & Predictive Analytics** — Chronological holdout comparison of weekly revenue forecasting models + interactive 3D K-Means RFM clustering with Elbow & Silhouette diagnostics.
7. **Business Recommendations & SQL Studio** — Data-grounded strategic initiatives across Revenue, Retention, and Operations plus an interactive read-only SQL Query Explorer.

> **Adding Screenshots:** Capture views from your live dashboard (ideally with the real Olist dataset loaded), save them into `assets/`, and uncomment these links:
> ```markdown
> ![Executive Overview](assets/01_executive_overview.png)
> ![AI & Predictive Analytics](assets/02_ai_predictive.png)
> ![Customer Analytics](assets/03_customer_analytics.png)
> ```

## SQL Analytics & Machine Learning
- **SQL Warehouse (`sql/analytics_queries.sql`)**: 12 modular queries covering executive KPIs, monthly trends, top 10 products, categories, regional & state sales, payment methods, order status, delivery SLA vs. ETA, repeat customers, new vs. returning buyers, and review sensitivity to delays.
- **Sales Forecasting (`src/ml/sales_forecasting.py`)**: Chronological train/test split evaluating **Naive 4-Week Moving Average**, **Ridge Regression**, **Random Forest**, and **Gradient Boosting** on MAE, RMSE, and MAPE.
- **Customer Segmentation (`src/ml/customer_segmentation.py`)**: Quartile RFM scoring (`rank(method="first")`) plus `log1p`-transformed, standardized **K-Means** clustering validated with Inertia (Elbow) and Silhouette Score.

## Testing & Quality Assurance
Run the full automated suite:
```bash
pytest -v
```
Tests validate schema checks, empty datasets, missing-file fallback, real-CSV upload & cache invalidation, deduplication, negative-price filtering, IQR outlier detection, SQL-to-Pandas KPI reconciliation, ML evaluation bounds, and all 7 Streamlit dashboard pages (including Dark/Light theme switching).

## Deploy to Streamlit Cloud
1. **Push this repository to GitHub** (public or private):
   ```powershell
   git remote add origin https://github.com/<your-username>/ecommerce-intelligence-platform.git
   git push -u origin main
   ```
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with your GitHub account.
3. Click **New app** and fill in:
   - **Repository:** `<your-username>/ecommerce-intelligence-platform`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. *(Optional)* Under **Advanced settings**, confirm Python version is **3.11** or **3.13** (no API keys or secrets are required).
5. Click **Deploy!**. On first boot, the app automatically runs the ETL pipeline in **Synthetic Demo Mode** (clearly labeled) and caches the SQLite database & ML artifacts. Users can also upload real Olist CSV files via the sidebar uploader.

## Security & Privacy
- `.streamlit/config.toml` enables `enableCORS = true`, `enableXsrfProtection = true`, `headless = true`, and `gatherUsageStats = false`.
- The sidebar CSV uploader strictly allowlists the 9 official Olist CSV filenames, preventing arbitrary file writes or path traversal.
- The Live SQL Studio opens SQLite in **read-only mode** (`mode=ro`) and blocks non-`SELECT`/`WITH` statements.
- `.gitignore` excludes `.env`, `secrets.toml`, `.streamlit/secrets.toml`, keys, virtual environments, and large local raw/processed datasets. No API keys or credentials are required or committed.

## Future Improvements
- Integrate Prophet / SARIMAX and exogenous promotional calendar flags (e.g., Black Friday) for forecasting.
- Add product co-occurrence market-basket analysis (`Apriori` / FP-Growth) for automated bundle recommendations.
- Add DuckDB execution mode and Parquet storage for multi-million-row scaling.
- Add a GitHub Actions CI workflow running `pytest -v` on every push and pull request.

---
Built for placement portfolios & learning. See [`docs/INTERVIEW_GUIDE.md`](docs/INTERVIEW_GUIDE.md) for concise interview talking points.
