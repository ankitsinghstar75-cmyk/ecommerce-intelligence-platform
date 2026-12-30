"""Exploratory Data Analysis (EDA) module using Matplotlib, Seaborn, and Plotly.

Generates publication-ready statistical summaries and saves static figures
to `reports/figures/` for placement portfolios and README documentation.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR, PALETTE

logger = logging.getLogger(__name__)

# Cohesive dark-navy / blue-purple-cyan visual style for exported figures
sns.set_theme(style="darkgrid")
plt.rcParams.update(
    {
        "figure.facecolor": "#0b1120",
        "axes.facecolor": "#111a30",
        "axes.edgecolor": "#263352",
        "axes.labelcolor": "#e2e8f0",
        "xtick.color": "#94a3b8",
        "ytick.color": "#94a3b8",
        "text.color": "#f1f5f9",
        "grid.color": "#1e2c4a",
        "grid.alpha": 0.65,
        "savefig.facecolor": "#0b1120",
        "savefig.dpi": 140,
        "font.size": 10,
    }
)


def compute_eda_summary(
    orders_master: pd.DataFrame,
    order_items_enriched: pd.DataFrame,
    customers_rfm: pd.DataFrame,
) -> Dict[str, Any]:
    """Compute univariate, bivariate, correlation, and distribution statistics."""
    valid = orders_master[orders_master["is_valid_sale"]].copy()
    if valid.empty:
        return {"error": "No valid sales records available for EDA."}

    # Numeric univariate profile
    num_cols = [
        c
        for c in ["order_revenue", "item_count", "freight_total", "delivery_days", "review_score", "payment_installments"]
        if c in valid.columns
    ]
    univariate_stats = (
        valid[num_cols]
        .describe(percentiles=[0.25, 0.5, 0.75, 0.95])
        .round(2)
        .T.reset_index()
        .rename(columns={"index": "metric"})
    )

    # Correlation matrix across operational & financial KPIs
    corr_cols = [
        c
        for c in [
            "order_revenue",
            "items_revenue",
            "freight_total",
            "item_count",
            "delivery_days",
            "delivery_delay_days",
            "review_score",
            "payment_installments",
        ]
        if c in valid.columns
    ]
    corr_matrix = valid[corr_cols].corr(numeric_only=True).round(3)

    # Day-of-week & hour-of-day ordering patterns
    dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    dow_sales = (
        valid.groupby("purchase_day_of_week", as_index=False)
        .agg(orders=("order_id", "nunique"), revenue=("order_revenue", "sum"))
    )
    dow_sales["purchase_day_of_week"] = pd.Categorical(
        dow_sales["purchase_day_of_week"], categories=dow_order, ordered=True
    )
    dow_sales = dow_sales.sort_values("purchase_day_of_week").reset_index(drop=True)

    hourly_sales = (
        valid.groupby("purchase_hour", as_index=False)
        .agg(orders=("order_id", "nunique"), revenue=("order_revenue", "sum"))
        .sort_values("purchase_hour")
    )

    # Payment breakdown
    payment_summary = (
        valid.groupby("primary_payment_type", as_index=False)
        .agg(
            orders=("order_id", "nunique"),
            revenue=("order_revenue", "sum"),
            avg_value=("order_revenue", "mean"),
            avg_installments=("payment_installments", "mean"),
        )
        .sort_values("revenue", ascending=False)
    )

    # Category summary
    valid_items = order_items_enriched[order_items_enriched["is_valid_sale"]].copy()
    category_summary = (
        valid_items.groupby("category_english", as_index=False)
        .agg(
            units_sold=("product_id", "count"),
            revenue=("price", "sum"),
            avg_price=("price", "mean"),
            freight_total=("freight_value", "sum"),
            avg_review=("review_score", "mean"),
        )
        .sort_values("revenue", ascending=False)
    )

    # Delivery vs review bivariate
    delivered = valid[valid["order_status"] == "delivered"].copy()
    if not delivered.empty and "delivery_delay_days" in delivered.columns:
        delivered["delay_group"] = np.where(delivered["is_late_delivery"], "Late", "On Time / Early")
        delivery_review_compare = (
            delivered.groupby("delay_group", as_index=False)
            .agg(
                orders=("order_id", "nunique"),
                avg_review=("review_score", "mean"),
                avg_delivery_days=("delivery_days", "mean"),
            )
        )
    else:
        delivery_review_compare = pd.DataFrame()

    repeat_rate = float(100.0 * customers_rfm["is_repeat"].mean()) if not customers_rfm.empty else 0.0

    return {
        "univariate_stats": univariate_stats,
        "corr_matrix": corr_matrix,
        "dow_sales": dow_sales,
        "hourly_sales": hourly_sales,
        "payment_summary": payment_summary,
        "category_summary": category_summary,
        "delivery_review_compare": delivery_review_compare,
        "repeat_customer_rate_pct": round(repeat_rate, 2),
    }


def generate_eda_figures(
    orders_master: pd.DataFrame,
    order_items_enriched: pd.DataFrame,
    output_dir: Path = FIGURES_DIR,
    is_synthetic: bool = True,
) -> list[Path]:
    """Generate and save core EDA figures using Matplotlib & Seaborn."""
    output_dir.mkdir(parents=True, exist_ok=True)
    valid = orders_master[orders_master["is_valid_sale"]].copy()
    valid_items = order_items_enriched[order_items_enriched["is_valid_sale"]].copy()
    if valid.empty:
        return []

    tag = " [SYNTHETIC DEMO DATA]" if is_synthetic else " [Olist Real Dataset]"
    saved: list[Path] = []

    # 1. Monthly Revenue & Orders Trend
    monthly = (
        valid.groupby("purchase_month", as_index=False)
        .agg(revenue=("order_revenue", "sum"), orders=("order_id", "nunique"))
        .sort_values("purchase_month")
    )
    fig, ax1 = plt.subplots(figsize=(11, 4.8))
    ax1.bar(monthly["purchase_month"], monthly["revenue"] / 1000.0, color=PALETTE["electric_blue"], alpha=0.82, label="Revenue (R$ K)")
    ax1.set_ylabel("Revenue (R$ Thousands)", color=PALETTE["primary_cyan"])
    ax1.tick_params(axis="x", rotation=45)
    ax2 = ax1.twinx()
    ax2.plot(monthly["purchase_month"], monthly["orders"], color=PALETTE["primary_cyan"], marker="o", linewidth=2.2, label="Orders")
    ax2.set_ylabel("Order Count", color=PALETTE["purple"])
    ax2.grid(False)
    plt.title(f"Monthly Revenue & Order Volume Trend{tag}", fontsize=13, fontweight="bold", pad=12)
    fig.tight_layout()
    p1 = output_dir / "01_monthly_sales_trend.png"
    fig.savefig(p1)
    plt.close(fig)
    saved.append(p1)

    # 2. Top 12 Product Categories by Revenue
    top_cats = (
        valid_items.groupby("category_english", as_index=False)["price"]
        .sum()
        .sort_values("price", ascending=False)
        .head(12)
        .sort_values("price", ascending=True)
    )
    fig, ax = plt.subplots(figsize=(10, 5.4))
    colors = sns.color_palette("cool", n_colors=len(top_cats))
    ax.barh(top_cats["category_english"], top_cats["price"] / 1000.0, color=colors)
    ax.set_xlabel("Item Revenue (R$ Thousands)")
    ax.set_title(f"Top 12 Product Categories by Revenue{tag}", fontsize=13, fontweight="bold", pad=12)
    fig.tight_layout()
    p2 = output_dir / "02_top_categories_revenue.png"
    fig.savefig(p2)
    plt.close(fig)
    saved.append(p2)

    # 3. Correlation Heatmap (Seaborn)
    corr_cols = [
        c for c in ["order_revenue", "freight_total", "item_count", "delivery_days", "delivery_delay_days", "review_score", "payment_installments"]
        if c in valid.columns
    ]
    corr = valid[corr_cols].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(8.6, 6.4))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="mako", vmin=-1, vmax=1, linewidths=0.5, ax=ax)
    ax.set_title(f"Feature Correlation Matrix{tag}", fontsize=13, fontweight="bold", pad=12)
    fig.tight_layout()
    p3 = output_dir / "03_correlation_heatmap.png"
    fig.savefig(p3)
    plt.close(fig)
    saved.append(p3)

    # 4. Delivery Days vs Review Score Distribution
    delivered = valid[(valid["order_status"] == "delivered") & valid["delivery_days"].notna() & valid["review_score"].notna()].copy()
    if not delivered.empty:
        delivered["review_bucket"] = delivered["review_score"].round().astype(int).clip(1, 5)
        fig, ax = plt.subplots(figsize=(9.5, 5.0))
        sns.boxplot(
            data=delivered[delivered["delivery_days"] <= 60],
            x="review_bucket",
            y="delivery_days",
            palette="viridis",
            hue="review_bucket",
            legend=False,
            ax=ax,
        )
        ax.set_xlabel("Customer Review Score (1 = Worst, 5 = Best)")
        ax.set_ylabel("Delivery Time (Days)")
        ax.set_title(f"Delivery Time vs. Customer Review Score{tag}", fontsize=13, fontweight="bold", pad=12)
        fig.tight_layout()
        p4 = output_dir / "04_delivery_vs_review_score.png"
        fig.savefig(p4)
        plt.close(fig)
        saved.append(p4)

    # 5. Order Value & Payment Method Distribution
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    capped = valid["order_revenue"].clip(upper=valid["order_revenue"].quantile(0.97))
    sns.histplot(capped, bins=35, kde=True, color=PALETTE["primary_cyan"], ax=axes[0])
    axes[0].set_title("Order Value Distribution (97th pct cap)")
    axes[0].set_xlabel("Order Revenue (R$)")

    pay_counts = valid["primary_payment_type"].value_counts()
    axes[1].bar(pay_counts.index, pay_counts.values, color=[PALETTE["violet"], PALETTE["electric_blue"], PALETTE["primary_cyan"], PALETTE["purple"]][: len(pay_counts)])
    axes[1].set_title("Orders by Primary Payment Method")
    axes[1].set_ylabel("Order Count")
    axes[1].tick_params(axis="x", rotation=20)
    fig.suptitle(f"Payment & Order Value Analysis{tag}", fontsize=13, fontweight="bold")
    fig.tight_layout()
    p5 = output_dir / "05_order_value_and_payments.png"
    fig.savefig(p5)
    plt.close(fig)
    saved.append(p5)

    logger.info("Generated %d EDA figures in %s", len(saved), output_dir)
    return saved


if __name__ == "__main__":
    from src.data_processing.pipeline import load_processed_artifacts

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    artifacts = load_processed_artifacts()
    generate_eda_figures(
        artifacts["orders_master"],
        artifacts["order_items_enriched"],
        is_synthetic=artifacts["metadata"]["is_synthetic"],
    )
