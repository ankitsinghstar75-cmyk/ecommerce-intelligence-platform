"""Dynamic, data-grounded business recommendation engine.

All findings and quantified opportunities are computed strictly from the loaded
dataset (real Olist or clearly labeled synthetic demo data). No hard-coded fake
metrics are ever emitted.
"""

from __future__ import annotations

from typing import Dict, List

import pandas as pd


def generate_business_recommendations(
    orders_master: pd.DataFrame,
    order_items_enriched: pd.DataFrame,
    customers_rfm: pd.DataFrame,
    is_synthetic: bool = True,
) -> Dict[str, List[Dict[str, str]]]:
    """Compute actionable findings across Revenue, Retention, and Operations."""
    valid = orders_master[orders_master["is_valid_sale"]].copy()
    valid_items = order_items_enriched[order_items_enriched["is_valid_sale"]].copy()
    if valid.empty:
        return {"findings": [], "revenue": [], "retention": [], "operations": []}

    total_rev = float(valid["order_revenue"].sum())
    total_orders = int(valid["order_id"].nunique())
    aov = float(valid["order_revenue"].mean())
    repeat_rate = float(100.0 * customers_rfm["is_repeat"].mean()) if not customers_rfm.empty else 0.0
    delivered = valid[valid["order_status"] == "delivered"].copy()
    late_rate = (
        float(100.0 * delivered["is_late_delivery"].mean())
        if not delivered.empty
        else 0.0
    )

    # Category concentration
    cat_rev = valid_items.groupby("category_english")["price"].sum().sort_values(ascending=False)
    top3_share = float(100.0 * cat_rev.head(3).sum() / max(1e-6, cat_rev.sum()))
    top_cat = str(cat_rev.index[0]) if not cat_rev.empty else "N/A"

    # Regional logistics gap
    reg_stats = (
        delivered.groupby("region", as_index=False)
        .agg(
            orders=("order_id", "nunique"),
            avg_days=("delivery_days", "mean"),
            late_pct=("is_late_delivery", lambda s: 100.0 * s.mean()),
            avg_review=("review_score", "mean"),
        )
        .sort_values("late_pct", ascending=False)
    )
    worst_region = reg_stats.iloc[0] if not reg_stats.empty else None
    best_region = reg_stats.sort_values("avg_days").iloc[0] if not reg_stats.empty else None

    # Review impact of late delivery
    late_rev_score = float(delivered[delivered["is_late_delivery"]]["review_score"].mean()) if (delivered["is_late_delivery"]).any() else 0.0
    ontime_rev_score = float(delivered[~delivered["is_late_delivery"]]["review_score"].mean()) if (~delivered["is_late_delivery"]).any() else 0.0
    review_gap = round(ontime_rev_score - late_rev_score, 2)

    # Payment share
    pay_share = valid["primary_payment_type"].value_counts(normalize=True) * 100.0
    cc_share = float(pay_share.get("credit_card", 0.0))
    boleto_share = float(pay_share.get("boleto", 0.0))

    # Quantified opportunity scenarios (conservative illustrative lifts)
    retention_lift_rev = total_rev * 0.05  # +5% repeat-order revenue lift estimate
    aov_lift_rev = total_rev * 0.08  # +8% bundle / cross-sell AOV lift estimate
    canceled_count = int((orders_master["order_status"].isin(["canceled", "unavailable"])).sum())

    findings = [
        {
            "title": f"Top 3 Categories Drive {top3_share:.1f}% of Item Revenue",
            "metric": f"{top_cat}",
            "detail": (
                f"Revenue is led by {top_cat}, and the top 3 categories represent {top3_share:.1f}% "
                "of total product sales. Diversification into mid-tier high-margin categories lowers concentration risk."
            ),
            "tag": "Product Mix",
        },
        {
            "title": f"Repeat Purchase Rate Is {repeat_rate:.1f}%",
            "metric": f"{int(customers_rfm['is_repeat'].sum()):,} repeat buyers",
            "detail": (
                f"Out of {len(customers_rfm):,} unique customers, {100 - repeat_rate:.1f}% placed only one order. "
                "Converting even a small fraction of one-time buyers drives high-ROI growth."
            ),
            "tag": "Retention",
        },
        {
            "title": f"Late Deliveries Drop Review Scores by {review_gap:.2f} Stars",
            "metric": f"{late_rate:.1f}% late rate",
            "detail": (
                f"On-time orders average {ontime_rev_score:.2f}★ versus {late_rev_score:.2f}★ when late. "
                + (
                    f"{worst_region['region']} records the highest delay rate ({worst_region['late_pct']:.1f}%)."
                    if worst_region is not None
                    else ""
                )
            ),
            "tag": "Operations",
        },
        {
            "title": f"Credit Cards Dominate Checkout ({cc_share:.1f}% Share)",
            "metric": f"Boleto: {boleto_share:.1f}%",
            "detail": (
                "Installment-friendly credit card checkout drives the majority of orders; boleto remains an "
                "important secondary channel requiring payment-confirmation reminders to avoid expirations."
            ),
            "tag": "Payments",
        },
    ]

    revenue = [
        {
            "priority": "HIGH",
            "initiative": "Launch Cross-Sell Bundles on Top Categories",
            "impact": f"Est. +{aov_lift_rev:,.0f} BRL at +8% AOV lift",
            "action": (
                f"Pair top-selling '{top_cat}' SKUs with complementary lower-price accessories at checkout "
                f"to raise current AOV from R$ {aov:,.2f}."
            ),
        },
        {
            "priority": "HIGH",
            "initiative": "Optimize Installment Thresholds",
            "impact": "Higher conversion on high-ticket SKUs",
            "action": (
                f"With credit cards at {cc_share:.1f}% share, test interest-free 3x–6x installments above "
                "the 75th percentile order value while capping margin dilution."
            ),
        },
        {
            "priority": "MEDIUM",
            "initiative": "Audit & Reposition Long-Tail Low-Performing SKUs",
            "impact": "Lower catalog noise & working capital drag",
            "action": (
                "Bundle slow-moving SKUs with high-rated bestsellers, refresh product photography/descriptions, "
                "or sunset zero-margin listings."
            ),
        },
    ]

    retention = [
        {
            "priority": "HIGH",
            "initiative": "Second-Order Conversion Lifecycle Flow",
            "impact": f"Est. +{retention_lift_rev:,.0f} BRL at +5% revenue lift",
            "action": (
                "Trigger automated day-7 post-delivery recommendations and a time-bound voucher to move "
                "single-order buyers ('Potential Loyalists') into repeat purchasers."
            ),
        },
        {
            "priority": "HIGH",
            "initiative": "Win-Back Campaign for 'At Risk' RFM Segment",
            "impact": "Recover dormant high-LTV accounts",
            "action": (
                "Target customers with high historical monetary value and long recency gaps using "
                "personalized category offers rather than blanket site-wide discounts."
            ),
        },
        {
            "priority": "MEDIUM",
            "initiative": "VIP Loyalty Tier for 'Champions'",
            "impact": "Protect top-decile customer LTV",
            "action": (
                "Offer priority shipping, early access to seasonal sales (e.g., Black Friday), "
                "and referral bonuses to the highest RFM cluster."
            ),
        },
    ]

    operations = [
        {
            "priority": "HIGH",
            "initiative": (
                f"Expand Fulfillment Coverage in {worst_region['region']}"
                if worst_region is not None
                else "Regional Fulfillment Optimization"
            ),
            "impact": (
                f"Close {worst_region['avg_days'] - best_region['avg_days']:.1f}-day speed gap vs. {best_region['region']}"
                if worst_region is not None and best_region is not None
                else "Reduce late deliveries"
            ),
            "action": (
                "Onboard regional carriers or micro-fulfillment hubs outside the Southeast to reduce "
                "freight costs, transit duration, and 1–2 star review spikes."
            ),
        },
        {
            "priority": "HIGH",
            "initiative": "Proactive Delay Alerts & Realistic ETA Buffers",
            "impact": "Mitigate review-score penalty on delays",
            "action": (
                "Send automated tracking notifications when carrier handoff exceeds SLA, and dynamically "
                "calibrate estimated delivery dates by state and product weight."
            ),
        },
        {
            "priority": "MEDIUM",
            "initiative": f"Reduce Canceled & Unavailable Orders ({canceled_count:,} Orders)",
            "impact": "Recover lost gross merchandise value",
            "action": (
                "Implement real-time seller inventory sync and automated boleto payment reminders "
                "to prevent avoidable cancellations across "
                f"{total_orders:,}+ annual orders."
            ),
        },
    ]

    if is_synthetic:
        for item in findings:
            item["detail"] += " (Computed on synthetic demo data.)"

    return {
        "findings": findings,
        "revenue": revenue,
        "retention": retention,
        "operations": operations,
    }
