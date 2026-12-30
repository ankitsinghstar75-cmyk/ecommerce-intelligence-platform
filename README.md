# E-Commerce Sales & Customer Intelligence Platform

An end-to-end, industry-style Data Analyst & Business Intelligence portfolio project built with **Python, SQL (SQLite), Pandas, Scikit-learn, Plotly, Matplotlib, Seaborn, and Streamlit**.

It analyzes multi-table e-commerce transactions modeled on the **Brazilian E-Commerce Public Dataset by Olist**, delivers a clean automated ETL pipeline, runs documented analytical SQL queries, trains and evaluates two practical Machine Learning models, and serves everything through a **7-page modern SaaS-inspired interactive dashboard** (Dark & Light themes).

> **Data Honesty & Provenance Notice:** If the real Olist CSV files are placed in `data/raw/`, the platform automatically detects and analyzes them with a green **Real Olist Dataset** badge. When those CSVs are absent, the platform runs a deterministic synthetic generator matching Olist's exact schema and prominently labels every view as **Synthetic Demo Data**—real-world findings are never fabricated.

---

## Table of Contents
1. [Problem Statement](#problem-statement)
2. [Project Objectives](#project-objectives)
3. [Technology Stack](#technology-stack)
4. [System Architecture](#system-architecture)
5. [Project Structure](#project-structure)
6. [Dataset Setup (Olist Kaggle Dataset)](#dataset-setup-olist-kaggle-dataset)
7. [Installation & Quick Start](#installation--quick-start)
8. [Dashboard Pages & Screenshots](#dashboard-pages--screenshots)
9. [SQL Analytics & Machine Learning](#sql-analytics--machine-learning)
10. [Key Findings & Business Recommendations](#key-findings--business-recommendations)
11. [Testing & Quality Assurance](#testing--quality-assurance)
12. [Future Improvements](#future-improvements)

---

## Problem Statement
Growing e-commerce marketplaces generate fragmented operational data across orders, line items, payments, reviews, customers, and sellers. Without a unified analytical warehouse and predictive intelligence layer, leadership struggles to answer core questions:
- Which categories and SKUs drive sustainable revenue versus long-tail drag?
- What is the true repeat-customer rate and lifetime value (LTV) across regions?
- How strongly do late deliveries impact customer review scores?
- Can we forecast near-term weekly revenue accurately compared to a simple baseline?

## Project Objectives
- Build a reproducible **Python ETL pipeline** with missing-value checks, deduplication, type casting, IQR outlier audits, and feature engineering.
- Construct a **SQLite analytical warehouse** with indexed normalized + fact tables and 12 documented SQL business queries.
- Perform comprehensive **Exploratory Data Analysis (EDA)** with Matplotlib, Seaborn, and Plotly.
- Implement and honestly evaluate **Sales Forecasting** (Baseline vs. Ridge, Random Forest, Gradient Boosting) and **RFM + K-Means Customer Segmentation**.
- Present insights inside a responsive, accessible **Streamlit SaaS dashboard** featuring Dark/Light themes and a live read-only SQL Explorer.
- Ensure reliability with automated **pytest** unit, data-validation, SQL, ML, and dashboard smoke tests.

## Technology Stack
| Layer | Tools |
|---|---|
| Core & Data Processing | Python 3.11+, Pandas, NumPy, SciPy |
| Database & SQL | SQLite3 (built-in), DuckDB-compatible analytical patterns |
| Visualization | Plotly, Matplotlib, Seaborn |
| Machine Learning | Scikit-learn (`Ridge`, `RandomForestRegressor`, `GradientBoostingRegressor`, `KMeans`, `StandardScaler`, `silhouette_score`) |
| Web Dashboard | Streamlit (custom glassmorphic CSS, Dark & Light themes) |
| Testing & Version Control | Pytest, Streamlit `AppTest`, Git & GitHub |

## System Architecture
```text
data/raw/*.csv  (Real Olist CSVs or clearly labeled Synthetic Demo Fallback)
        │
        ▼
src/data_processing/loader.py     ──► File discovery & fallback guardrails
src/data_processing/cleaner.py    ──► Deduplication, casting, IQR outliers, feature engineering
src/data_processing/pipeline.py   ──► Orchestrates ETL → saves CSV marts & quality audit JSON
        │
        ▼
src/analytics/sql_engine.py       ──► Indexed SQLite database (data/processed/ecommerce_olist.db)
sql/analytics_queries.sql         ──► 12 documented SQL queries (KPIs, cohorts, ops, payments)
        │
        ├──► src/analytics/eda.py            ──► Univariate/bivariate stats + static PNG figures
        ├──► src/analytics/recommendations.py ──► Dynamic data-grounded strategic actions
        ├──► src/ml/sales_forecasting.py     ──► Chronological train/test forecasting benchmark
        └──► src/ml/customer_segmentation.py ──► Log-scaled RFM + K-Means + Silhouette/Elbow
        │
        ▼
app.py + dashboard/pages/*.py     ──► 7-page interactive Streamlit dashboard + SQL Studio
```

## Project Structure
```text
ecommerce-intelligence-platform/
├── app.py                              # Main Streamlit entry point
├── requirements.txt                    # Open-source dependencies
├── .gitignore                          # Excludes venv, caches, secrets & large local CSVs/DBs
├── .streamlit/config.toml              # Theme & server defaults
├── assets/                             # README screenshots & visual assets
├── data/
│   ├── raw/                            # Place Kaggle Olist CSV files here
│   └── processed/                      # Cleaned CSV marts, SQLite DB & quality audit JSON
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
    ├── test_pipeline.py                # ETL, schema, missing-file, outlier tests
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
3. Alternatively, upload them directly using the **"Dataset Setup & Upload"** expander inside the dashboard sidebar and click **Rebuild Data Pipeline**.

## Installation & Quick Start
```bash
# 1. Create and activate virtual environment (Windows PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the ETL pipeline & build the SQLite database
python -m src.data_processing.pipeline

# 4. Generate static Matplotlib/Seaborn EDA charts
python -m src.analytics.eda

# 5. Launch the interactive Streamlit dashboard
streamlit run app.py
```

The dashboard opens locally at `http://localhost:8501`.

## Dashboard Pages & Screenshots
1. **Executive Overview** — Headline KPIs, MoM growth, dual-axis revenue/order velocity, regional share, AOV trend, monthly KPI table, and data-quality audit.
2. **Sales Analytics** — Daily sales with 7D/30D moving averages, Day × Hour order heatmap, payment method economics, category treemap, and top-selling products.
3. **Customer Analytics** — New vs. returning revenue, repeat vs. one-time split, RFM segmentation preview, interactive Brazil state map, and monthly cohort retention heatmap.
4. **Product Analytics** — Category volume/price/rating bubble matrix, Pareto 80% concentration curve, best-selling products, and long-tail underperforming SKU table.
5. **Delivery & Operations** — Avg delivery time vs. ETA, late-delivery rate, order status funnel, delay-impact on customer review scores, and state-wise SLA leaderboard.
6. **AI & Predictive Analytics** — Chronological holdout comparison of weekly revenue forecasting models + interactive 3D K-Means RFM clustering with Elbow & Silhouette diagnostics.
7. **Business Recommendations & SQL Studio** — Data-grounded strategic initiatives across Revenue, Retention, and Operations plus an interactive read-only SQL Query Explorer.

> *Tip:* After running the dashboard with the real Olist dataset, save screenshots into `assets/` and link them here:
> `![Executive Overview](assets/executive_overview.png)`

## SQL Analytics & Machine Learning
- **SQL Warehouse (`sql/analytics_queries.sql`)**: 12 modular queries covering executive KPIs, monthly trends, top 10 products, categories, regional & state sales, payment methods, order status, delivery SLA vs. ETA, repeat customers, new vs. returning buyers, and review sensitivity to delays.
- **Sales Forecasting (`src/ml/sales_forecasting.py`)**: Strictly chronological train/test split evaluating **Naive 4-Week Moving Average**, **Ridge Regression**, **Random Forest**, and **Gradient Boosting** on MAE, RMSE, and MAPE.
- **Customer Segmentation (`src/ml/customer_segmentation.py`)**: Quartile RFM scoring (`rank(method="first")` safe for frequency ties) plus `log1p`-transformed, standardized **K-Means** clustering validated with Inertia (Elbow) and Silhouette Score.

## Key Findings & Business Recommendations
Because the platform dynamically computes metrics from whichever dataset is loaded (real Olist vs. synthetic demo), exact numbers are shown live inside **Page 7: Business Recommendations** and never hard-coded. Core strategic pillars include:
- **Revenue Growth:** Cross-sell bundles on top categories, installment threshold optimization, and long-tail SKU merchandising.
- **Customer Retention:** Day-7 second-order nurture flows, targeted win-back offers for *At Risk* RFM cohorts, and VIP perks for *Champions*.
- **Operations:** Regional carrier expansion to close delivery-time gaps, proactive delay alerts, and realistic ETA calibration to protect 1–5 star ratings.

## Testing & Quality Assurance
Run the full automated suite:
```bash
pytest -v
```
Tests validate schema errors, empty datasets, missing-file fallback, deduplication, negative-price filtering, IQR outlier detection, SQL-to-Pandas KPI reconciliation, ML evaluation bounds, and all 7 Streamlit dashboard pages (including Dark/Light theme switching).

## Future Improvements
- Integrate Prophet / SARIMAX and exogenous promotional calendar flags (e.g., Black Friday) for forecasting.
- Add product co-occurrence market-basket analysis (`Apriori` / FP-Growth) for automated bundle recommendations.
- Add DuckDB execution mode and Parquet storage for multi-million-row scaling.
- Deploy to Streamlit Community Cloud with automated GitHub Actions CI (`pytest` + lint).

---
Built for placement portfolios & learning. See [`docs/INTERVIEW_GUIDE.md`](docs/INTERVIEW_GUIDE.md) for concise interview talking points.
