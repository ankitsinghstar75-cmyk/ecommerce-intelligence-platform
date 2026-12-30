"""Data cleaning, validation, outlier detection, and feature engineering pipeline."""

from __future__ import annotations

import logging
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

from src.config import BRAZIL_STATE_INFO

logger = logging.getLogger(__name__)

ORDER_DATETIME_COLS = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
]

# Precomputed vectorized lookup maps avoid per-row Python lambdas on 100k+ rows
STATE_REGION_MAP = {st: info["region"] for st, info in BRAZIL_STATE_INFO.items()}
STATE_NAME_MAP = {st: info["name"] for st, info in BRAZIL_STATE_INFO.items()}


def detect_missing_and_duplicates(tables: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    """Audit raw tables for row counts, missing values, and duplicate rows."""
    report: Dict[str, Any] = {}
    for name, df in tables.items():
        if df is None or df.empty:
            report[name] = {
                "rows": 0,
                "columns": 0,
                "duplicate_rows": 0,
                "missing_values": {},
                "total_missing": 0,
            }
            continue
        missing_series = df.isna().sum()
        missing_nonzero = {
            col: int(cnt) for col, cnt in missing_series.items() if cnt > 0
        }
        report[name] = {
            "rows": int(len(df)),
            "columns": int(len(df.columns)),
            "duplicate_rows": int(df.duplicated().sum()),
            "missing_values": missing_nonzero,
            "total_missing": int(missing_series.sum()),
        }
    return report


def detect_outliers_iqr(series: pd.Series, multiplier: float = 1.5) -> Dict[str, Any]:
    """Identify numeric outliers using the Interquartile Range (IQR) method."""
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return {"q1": 0.0, "q3": 0.0, "iqr": 0.0, "lower": 0.0, "upper": 0.0, "outlier_count": 0, "outlier_pct": 0.0}
    q1 = float(clean.quantile(0.25))
    q3 = float(clean.quantile(0.75))
    iqr = q3 - q1
    lower = q1 - multiplier * iqr
    upper = q3 + multiplier * iqr
    outlier_count = int(((clean < lower) | (clean > upper)).sum())
    return {
        "q1": round(q1, 2),
        "q3": round(q3, 2),
        "iqr": round(iqr, 2),
        "lower": round(lower, 2),
        "upper": round(upper, 2),
        "outlier_count": outlier_count,
        "outlier_pct": round(100.0 * outlier_count / len(clean), 2),
    }


def validate_core_tables(tables: Dict[str, pd.DataFrame]) -> None:
    """Validate that required tables exist, are non-empty, and contain key columns."""
    required_schema = {
        "orders": ["order_id", "customer_id", "order_status", "order_purchase_timestamp"],
        "order_items": ["order_id", "order_item_id", "product_id", "price", "freight_value"],
        "customers": ["customer_id", "customer_unique_id", "customer_state"],
        "products": ["product_id", "product_category_name"],
        "payments": ["order_id", "payment_type", "payment_value"],
    }
    for table_name, req_cols in required_schema.items():
        if table_name not in tables or tables[table_name] is None or tables[table_name].empty:
            raise ValueError(f"Required table '{table_name}' is missing or empty.")
        missing_cols = [c for c in req_cols if c not in tables[table_name].columns]
        if missing_cols:
            raise ValueError(f"Table '{table_name}' missing required columns: {missing_cols}")


def clean_tables(tables: Dict[str, pd.DataFrame]) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Any]]:
    """Clean, cast types, deduplicate, and standardize all Olist tables."""
    validate_core_tables(tables)
    raw_audit = detect_missing_and_duplicates(tables)

    cleaned: Dict[str, pd.DataFrame] = {}

    # Orders
    orders = tables["orders"].copy()
    orders = orders.drop_duplicates(subset=["order_id"], keep="first")
    orders["order_status"] = orders["order_status"].astype(str).str.strip().str.lower()
    for col in ORDER_DATETIME_COLS:
        if col in orders.columns:
            orders[col] = pd.to_datetime(orders[col], errors="coerce")
    orders = orders.dropna(subset=["order_id", "customer_id", "order_purchase_timestamp"])
    cleaned["orders"] = orders

    # Order Items
    items = tables["order_items"].copy()
    items = items.drop_duplicates(subset=["order_id", "order_item_id"], keep="first")
    items["price"] = pd.to_numeric(items["price"], errors="coerce")
    items["freight_value"] = pd.to_numeric(items["freight_value"], errors="coerce").fillna(0.0)
    if "shipping_limit_date" in items.columns:
        items["shipping_limit_date"] = pd.to_datetime(items["shipping_limit_date"], errors="coerce")
    # Remove invalid negative/zero prices
    items = items.dropna(subset=["order_id", "product_id", "price"])
    items = items[(items["price"] >= 0) & (items["freight_value"] >= 0)].copy()
    items["item_total_value"] = items["price"] + items["freight_value"]
    cleaned["order_items"] = items

    # Customers
    customers = tables["customers"].copy()
    customers = customers.drop_duplicates(subset=["customer_id"], keep="first")
    customers["customer_state"] = customers["customer_state"].astype(str).str.strip().str.upper()
    if "customer_city" in customers.columns:
        customers["customer_city"] = customers["customer_city"].astype(str).str.strip().str.title()
    customers["region"] = customers["customer_state"].map(STATE_REGION_MAP).fillna("Other")
    customers["state_name"] = customers["customer_state"].map(STATE_NAME_MAP).fillna(customers["customer_state"])
    cleaned["customers"] = customers

    # Products + English translation
    products = tables["products"].copy()
    products = products.drop_duplicates(subset=["product_id"], keep="first")
    products["product_category_name"] = (
        products["product_category_name"].fillna("unknown").astype(str).str.strip().str.lower()
    )
    cat_trans = tables.get("category_translation", pd.DataFrame())
    if cat_trans is not None and not cat_trans.empty and {
        "product_category_name",
        "product_category_name_english",
    }.issubset(cat_trans.columns):
        cat_trans_clean = cat_trans.drop_duplicates(subset=["product_category_name"]).copy()
        cat_trans_clean["product_category_name"] = (
            cat_trans_clean["product_category_name"].astype(str).str.strip().str.lower()
        )
        cat_trans_clean["product_category_name_english"] = (
            cat_trans_clean["product_category_name_english"].astype(str).str.strip().str.lower()
        )
        products = products.merge(
            cat_trans_clean[["product_category_name", "product_category_name_english"]],
            on="product_category_name",
            how="left",
        )
        cleaned["category_translation"] = cat_trans_clean
    else:
        products["product_category_name_english"] = products["product_category_name"]
        cleaned["category_translation"] = pd.DataFrame(
            columns=["product_category_name", "product_category_name_english"]
        )

    products["category_english"] = (
        products["product_category_name_english"]
        .fillna(products["product_category_name"])
        .replace({"unknown": "uncategorized"})
        .str.replace("_", " ", regex=False)
        .str.title()
    )
    # Handle Olist's historic typo columns safely
    for num_col in [
        "product_weight_g",
        "product_length_cm",
        "product_height_cm",
        "product_width_cm",
        "product_photos_qty",
    ]:
        if num_col in products.columns:
            products[num_col] = pd.to_numeric(products[num_col], errors="coerce")
            median_val = products[num_col].median()
            products[num_col] = products[num_col].fillna(0.0 if pd.isna(median_val) else median_val)
    cleaned["products"] = products

    # Payments
    payments = tables["payments"].copy()
    payments = payments.drop_duplicates()
    payments["payment_type"] = (
        payments["payment_type"].fillna("unknown").astype(str).str.strip().str.lower()
    )
    payments["payment_value"] = pd.to_numeric(payments["payment_value"], errors="coerce").fillna(0.0)
    if "payment_installments" in payments.columns:
        payments["payment_installments"] = (
            pd.to_numeric(payments["payment_installments"], errors="coerce").fillna(1).clip(lower=1).astype(int)
        )
    else:
        payments["payment_installments"] = 1
    payments = payments[payments["payment_value"] >= 0].copy()
    cleaned["payments"] = payments

    # Reviews (optional)
    reviews = tables.get("reviews", pd.DataFrame())
    if reviews is not None and not reviews.empty:
        rev = reviews.copy()
        rev = rev.drop_duplicates(subset=["review_id", "order_id"], keep="first")
        rev["review_score"] = pd.to_numeric(rev["review_score"], errors="coerce")
        if "review_creation_date" in rev.columns:
            rev["review_creation_date"] = pd.to_datetime(rev["review_creation_date"], errors="coerce")
        if "review_answer_timestamp" in rev.columns:
            rev["review_answer_timestamp"] = pd.to_datetime(rev["review_answer_timestamp"], errors="coerce")
        cleaned["reviews"] = rev
    else:
        cleaned["reviews"] = pd.DataFrame(columns=["review_id", "order_id", "review_score"])

    # Sellers (optional)
    sellers = tables.get("sellers", pd.DataFrame())
    if sellers is not None and not sellers.empty:
        sel = sellers.drop_duplicates(subset=["seller_id"], keep="first").copy()
        if "seller_state" in sel.columns:
            sel["seller_state"] = sel["seller_state"].astype(str).str.strip().str.upper()
        cleaned["sellers"] = sel
    else:
        cleaned["sellers"] = pd.DataFrame(columns=["seller_id", "seller_state"])

    # Geolocation (optional - aggregated by zip prefix for lightweight querying)
    geo = tables.get("geolocation", pd.DataFrame())
    if geo is not None and not geo.empty:
        geo_c = geo.copy()
        if {"geolocation_lat", "geolocation_lng", "geolocation_state"}.issubset(geo_c.columns):
            geo_c["geolocation_lat"] = pd.to_numeric(geo_c["geolocation_lat"], errors="coerce")
            geo_c["geolocation_lng"] = pd.to_numeric(geo_c["geolocation_lng"], errors="coerce")
            # Filter Brazil bounding box to remove corrupted coordinates
            geo_c = geo_c[
                geo_c["geolocation_lat"].between(-34.0, 6.0)
                & geo_c["geolocation_lng"].between(-74.0, -34.0)
            ]
            cleaned["geolocation"] = geo_c.drop_duplicates().copy()
        else:
            cleaned["geolocation"] = geo_c.drop_duplicates().copy()
    else:
        cleaned["geolocation"] = pd.DataFrame()

    clean_audit = detect_missing_and_duplicates(cleaned)
    outliers = {
        "item_price": detect_outliers_iqr(cleaned["order_items"]["price"]),
        "freight_value": detect_outliers_iqr(cleaned["order_items"]["freight_value"]),
        "payment_value": detect_outliers_iqr(cleaned["payments"]["payment_value"]),
    }

    quality_report: Dict[str, Any] = {
        "raw_audit": raw_audit,
        "clean_audit": clean_audit,
        "duplicates_removed": {
            t: max(0, raw_audit[t]["rows"] - clean_audit[t]["rows"]) for t in raw_audit
        },
        "outliers_iqr": outliers,
    }
    return cleaned, quality_report


def build_master_tables(
    cleaned: Dict[str, pd.DataFrame],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Merge cleaned tables and engineer business analytics features.

    Returns:
        (orders_master, order_items_enriched, customers_rfm)
    """
    orders = cleaned["orders"]
    items = cleaned["order_items"]
    customers = cleaned["customers"]
    products = cleaned["products"]
    payments = cleaned["payments"]
    reviews = cleaned["reviews"]

    # Aggregate items to order level
    items_agg = (
        items.groupby("order_id", as_index=False)
        .agg(
            item_count=("order_item_id", "count"),
            items_revenue=("price", "sum"),
            freight_total=("freight_value", "sum"),
            gross_order_value=("item_total_value", "sum"),
        )
    )

    # Aggregate payments to order level + dominant payment type
    pay_sorted = payments.sort_values(["order_id", "payment_value"], ascending=[True, False])
    primary_pay = pay_sorted.drop_duplicates(subset=["order_id"], keep="first")[
        ["order_id", "payment_type"]
    ].rename(columns={"payment_type": "primary_payment_type"})
    pay_agg = (
        payments.groupby("order_id", as_index=False)
        .agg(
            payment_total=("payment_value", "sum"),
            payment_installments=("payment_installments", "max"),
            payment_records=("payment_type", "count"),
        )
        .merge(primary_pay, on="order_id", how="left")
    )

    # Aggregate reviews to order level
    if not reviews.empty and "review_score" in reviews.columns:
        rev_agg = (
            reviews.groupby("order_id", as_index=False)
            .agg(review_score=("review_score", "mean"))
        )
    else:
        rev_agg = pd.DataFrame(columns=["order_id", "review_score"])

    # Merge orders master
    orders_master = (
        orders.merge(
            customers[
                ["customer_id", "customer_unique_id", "customer_city", "customer_state", "state_name", "region"]
            ],
            on="customer_id",
            how="left",
        )
        .merge(items_agg, on="order_id", how="left")
        .merge(pay_agg, on="order_id", how="left")
        .merge(rev_agg, on="order_id", how="left")
    )

    # Use payment_total as order revenue where available, otherwise gross_order_value
    orders_master["item_count"] = orders_master["item_count"].fillna(0).astype(int)
    orders_master["items_revenue"] = orders_master["items_revenue"].fillna(0.0)
    orders_master["freight_total"] = orders_master["freight_total"].fillna(0.0)
    orders_master["gross_order_value"] = orders_master["gross_order_value"].fillna(0.0)
    orders_master["order_revenue"] = np.where(
        orders_master["payment_total"].fillna(0) > 0,
        orders_master["payment_total"].fillna(0),
        orders_master["gross_order_value"],
    )
    orders_master["primary_payment_type"] = orders_master["primary_payment_type"].fillna("unknown")
    orders_master["payment_installments"] = orders_master["payment_installments"].fillna(1).astype(int)

    # Temporal feature engineering
    ts = orders_master["order_purchase_timestamp"]
    orders_master["purchase_date"] = ts.dt.date.astype(str)
    orders_master["purchase_year"] = ts.dt.year
    orders_master["purchase_month"] = ts.dt.to_period("M").astype(str)
    orders_master["purchase_quarter"] = ts.dt.to_period("Q").astype(str)
    orders_master["purchase_day_of_week"] = ts.dt.day_name()
    orders_master["purchase_weekday_num"] = ts.dt.day_of_week
    orders_master["purchase_hour"] = ts.dt.hour

    # Delivery performance features
    if "order_delivered_customer_date" in orders_master.columns:
        orders_master["delivery_days"] = (
            (orders_master["order_delivered_customer_date"] - orders_master["order_purchase_timestamp"])
            .dt.total_seconds()
            / 86400.0
        )
        orders_master["estimated_days"] = (
            (orders_master["order_estimated_delivery_date"] - orders_master["order_purchase_timestamp"])
            .dt.total_seconds()
            / 86400.0
        )
        orders_master["delivery_delay_days"] = (
            (orders_master["order_delivered_customer_date"] - orders_master["order_estimated_delivery_date"])
            .dt.total_seconds()
            / 86400.0
        )
        orders_master["is_late_delivery"] = (
            orders_master["delivery_delay_days"].fillna(-1) > 0
        ) & orders_master["order_delivered_customer_date"].notna()
    else:
        orders_master["delivery_days"] = np.nan
        orders_master["estimated_days"] = np.nan
        orders_master["delivery_delay_days"] = np.nan
        orders_master["is_late_delivery"] = False

    if "order_approved_at" in orders_master.columns:
        orders_master["approval_hours"] = (
            (orders_master["order_approved_at"] - orders_master["order_purchase_timestamp"])
            .dt.total_seconds()
            / 3600.0
        )
    else:
        orders_master["approval_hours"] = np.nan

    # Flag non-canceled valid sales orders
    orders_master["is_valid_sale"] = ~orders_master["order_status"].isin(["canceled", "unavailable"])

    # Repeat customer flag & cohort month (single filtered valid-orders slice)
    valid_orders_pre = orders_master[orders_master["is_valid_sale"]]
    valid_counts = (
        valid_orders_pre
        .groupby("customer_unique_id")["order_id"]
        .count()
        .rename("customer_order_count")
    )
    first_purchase = (
        orders_master.groupby("customer_unique_id")["order_purchase_timestamp"]
        .min()
        .dt.to_period("M")
        .astype(str)
        .rename("cohort_month")
    )
    orders_master = orders_master.merge(valid_counts, on="customer_unique_id", how="left")
    orders_master = orders_master.merge(first_purchase, on="customer_unique_id", how="left")
    orders_master["customer_order_count"] = orders_master["customer_order_count"].fillna(0).astype(int)
    orders_master["is_repeat_customer"] = orders_master["customer_order_count"] > 1
    orders_master["customer_type"] = np.where(
        orders_master["purchase_month"] == orders_master["cohort_month"],
        "New",
        "Returning",
    )

    # Enriched order items table
    order_items_enriched = (
        items.merge(
            products[
                [
                    "product_id",
                    "product_category_name",
                    "category_english",
                    "product_weight_g",
                ]
            ],
            on="product_id",
            how="left",
        )
        .merge(
            orders_master[
                [
                    "order_id",
                    "order_status",
                    "order_purchase_timestamp",
                    "purchase_month",
                    "purchase_date",
                    "customer_unique_id",
                    "customer_state",
                    "region",
                    "is_valid_sale",
                    "review_score",
                    "delivery_days",
                    "is_late_delivery",
                ]
            ],
            on="order_id",
            how="left",
        )
    )
    order_items_enriched["category_english"] = order_items_enriched["category_english"].fillna("Uncategorized")

    # RFM customer summary (using valid sales orders)
    valid_orders = orders_master[orders_master["is_valid_sale"]].copy()
    if valid_orders.empty:
        customers_rfm = pd.DataFrame(
            columns=[
                "customer_unique_id",
                "recency_days",
                "frequency",
                "monetary",
                "avg_order_value",
                "avg_review_score",
                "customer_state",
                "region",
                "first_purchase_date",
                "last_purchase_date",
                "is_repeat",
            ]
        )
    else:
        snapshot_date = valid_orders["order_purchase_timestamp"].max() + pd.Timedelta(days=1)
        customers_rfm = (
            valid_orders.groupby("customer_unique_id", as_index=False)
            .agg(
                last_purchase_date=("order_purchase_timestamp", "max"),
                first_purchase_date=("order_purchase_timestamp", "min"),
                frequency=("order_id", "nunique"),
                monetary=("order_revenue", "sum"),
                avg_review_score=("review_score", "mean"),
                customer_state=("customer_state", "first"),
                region=("region", "first"),
            )
        )
        customers_rfm["recency_days"] = (
            (snapshot_date - customers_rfm["last_purchase_date"]).dt.total_seconds() / 86400.0
        ).round(1)
        customers_rfm["monetary"] = customers_rfm["monetary"].round(2)
        customers_rfm["avg_order_value"] = (customers_rfm["monetary"] / customers_rfm["frequency"]).round(2)
        customers_rfm["is_repeat"] = customers_rfm["frequency"] > 1
        customers_rfm["tenure_days"] = (
            (customers_rfm["last_purchase_date"] - customers_rfm["first_purchase_date"]).dt.total_seconds() / 86400.0
        ).round(1)

    return orders_master, order_items_enriched, customers_rfm
