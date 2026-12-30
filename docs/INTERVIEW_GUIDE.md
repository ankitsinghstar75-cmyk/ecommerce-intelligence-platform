# Placement Interview Guide — E-Commerce Sales & Customer Intelligence Platform

Use this guide to confidently walk recruiters and interviewers through every technical and business layer of the project.

## 1. 60-Second Elevator Pitch
> "I built an end-to-end **E-Commerce Sales & Customer Intelligence Platform** modeled on the Brazilian E-Commerce Public Dataset by Olist. It combines a modular Python ETL pipeline (deduplication, missing-value handling, IQR outlier detection, feature engineering), a normalized SQLite data warehouse with 12 documented business SQL queries, exploratory data analysis with Matplotlib/Seaborn/Plotly, two evaluated machine learning workflows (chronological time-series revenue forecasting and log-scaled RFM K-Means clustering), and a 7-page interactive SaaS-style Streamlit dashboard with automated pytest tests."

## 2. Architecture Walkthrough
```
data/raw/*.csv (Olist Kaggle CSVs or clearly labeled synthetic fallback)
       │
       ▼
src/data_processing/loader.py     → Schema discovery & safe fallback
src/data_processing/cleaner.py    → Deduplication, type casting, IQR outlier audit, feature engineering
src/data_processing/pipeline.py   → Orchestrates ETL, writes CSV marts & JSON audit report
       │
       ▼
src/analytics/sql_engine.py       → Loads normalized + fact tables into SQLite with indexes
sql/analytics_queries.sql         → 12 documented KPI, cohort, product, payment & ops queries
       │
       ├──► src/analytics/eda.py            → Univariate, bivariate, correlations & static figures
       ├──► src/analytics/recommendations.py → Dynamic data-grounded business recommendations
       ├──► src/ml/sales_forecasting.py     → Baseline vs Ridge vs RF vs Gradient Boosting (time split)
       └──► src/ml/customer_segmentation.py → Quartile RFM + log-scaled K-Means + Silhouette/Elbow
       │
       ▼
app.py + dashboard/pages/*.py     → 7-page interactive Streamlit SaaS dashboard (Dark/Light themes)
```

## 3. Common Interview Questions & Strong Answers

### Q1: Why did you separate `customer_id` and `customer_unique_id`?
In Olist's schema, `customer_id` is regenerated **per order**, so counting `DISTINCT customer_id` falsely makes every customer look like a one-time buyer. Grouping by `customer_unique_id` accurately measures repeat buyers, lifetime value (LTV), and RFM frequency.

### Q2: Why did you use a chronological train/test split for sales forecasting instead of `train_test_split(..., shuffle=True)`?
Random shuffling leaks future observations into training (data leakage), artificially inflating accuracy. Forecasting always trains on the past and evaluates on future holdout weeks.

### Q3: Why benchmark ML models against a 4-week moving average baseline?
A model is only valuable if it beats a simple, cheap baseline. Always comparing **MAE, RMSE, and MAPE** against a naive moving average proves engineering rigor and honesty about model performance.

### Q4: Why apply `np.log1p()` and `StandardScaler` before K-Means on RFM?
K-Means uses Euclidean distance. Monetary spend and order frequency are heavily right-skewed; without log-transforming and standardizing, large spend values dominate distance calculations and hide meaningful recency/frequency patterns.

### Q5: How do you handle `customer_unique_id` frequency ties in RFM quartile scoring?
Many e-commerce customers order only once, so naive `pd.qcut(frequency, 4)` crashes with duplicate bin edges. Ranking first (`rank(method="first")`) guarantees clean quartile buckets without errors.

### Q6: How do you test and validate data quality?
We automated **unit and integration tests in `pytest`** covering schema validation, empty DataFrames, missing files, duplicate removal, negative-price filtering, IQR outlier detection, SQL-vs-Pandas KPI reconciliation, forecasting output bounds, and clustering evaluation metrics.

### Q7: How does the project handle real vs. synthetic data honestly?
If the real Kaggle Olist CSVs exist in `data/raw/`, the pipeline automatically loads them and displays a green **Real Olist Dataset** badge. When absent, it runs a deterministic synthetic generator matching Olist's exact schema and prominently labels every chart, table, and badge as **Synthetic Demo Data**—never fabricating real-world claims.
