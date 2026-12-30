"""RFM analysis and K-Means customer segmentation module."""

from __future__ import annotations

import logging
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

SEGMENT_PROFILES = {
    "Champions": {
        "description": "High-spend, recent, and most frequent customers driving disproportionate lifetime value.",
        "action": "Invite to VIP loyalty tier, early-access launches, and referral rewards.",
        "color": "#22d3ee",
    },
    "Loyal Customers": {
        "description": "Active repeat buyers with healthy order frequency and solid satisfaction.",
        "action": "Cross-sell complementary categories and offer tiered free-shipping perks.",
        "color": "#3b82f6",
    },
    "Potential Loyalists": {
        "description": "Recent buyers with promising spend who could convert into repeat customers.",
        "action": "Trigger post-purchase nurture flows and second-order discount incentives.",
        "color": "#8b5cf6",
    },
    "At Risk": {
        "description": "Previously valuable customers who have not purchased recently.",
        "action": "Launch win-back email/WhatsApp campaigns with personalized product bundles.",
        "color": "#f59e0b",
    },
    "Hibernating": {
        "description": "Inactive, low-frequency, and low-spend customers with long recency gaps.",
        "action": "Use low-cost automated re-engagement or suppress from high-CPA ad spend.",
        "color": "#f43f5e",
    },
}


def compute_rfm_scores(customers_rfm: pd.DataFrame) -> pd.DataFrame:
    """Assign quartile-based R, F, M scores (1–4) safely even with heavy frequency ties."""
    df = customers_rfm.copy()
    if df.empty:
        return df

    # Recency: lower days = better score (4)
    df["r_score"] = pd.qcut(df["recency_days"].rank(method="first"), q=4, labels=[4, 3, 2, 1]).astype(int)
    # Frequency: higher orders = better score (4)
    df["f_score"] = pd.qcut(df["frequency"].rank(method="first"), q=4, labels=[1, 2, 3, 4]).astype(int)
    # Monetary: higher spend = better score (4)
    df["m_score"] = pd.qcut(df["monetary"].rank(method="first"), q=4, labels=[1, 2, 3, 4]).astype(int)
    df["rfm_score"] = df["r_score"] + df["f_score"] + df["m_score"]
    df["rfm_code"] = df["r_score"].astype(str) + df["f_score"].astype(str) + df["m_score"].astype(str)
    return df


def _label_clusters_by_value(cluster_summary: pd.DataFrame, k: int) -> Dict[int, str]:
    """Map numeric cluster IDs to human-readable business segments deterministically."""
    ranked = cluster_summary.copy()
    # Normalize metrics to compute a value-recency composite rank
    rec_norm = 1.0 - (ranked["recency_days"] - ranked["recency_days"].min()) / max(
        1e-6, ranked["recency_days"].max() - ranked["recency_days"].min()
    )
    freq_norm = (ranked["frequency"] - ranked["frequency"].min()) / max(
        1e-6, ranked["frequency"].max() - ranked["frequency"].min()
    )
    mon_norm = (ranked["monetary"] - ranked["monetary"].min()) / max(
        1e-6, ranked["monetary"].max() - ranked["monetary"].min()
    )
    ranked["value_index"] = 0.35 * rec_norm + 0.30 * freq_norm + 0.35 * mon_norm
    ordered_ids = ranked.sort_values("value_index", ascending=False)["cluster_id"].tolist()

    label_pools = {
        2: ["Champions", "Hibernating"],
        3: ["Champions", "Potential Loyalists", "At Risk"],
        4: ["Champions", "Loyal Customers", "Potential Loyalists", "Hibernating"],
        5: ["Champions", "Loyal Customers", "Potential Loyalists", "At Risk", "Hibernating"],
    }
    labels = label_pools.get(k, [f"Segment {i+1}" for i in range(k)])
    return {cid: labels[idx] for idx, cid in enumerate(ordered_ids)}


def run_customer_segmentation(
    customers_rfm: pd.DataFrame,
    n_clusters: int = 4,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Run log-scaled K-Means clustering on RFM features with elbow & silhouette evaluation."""
    if customers_rfm is None or customers_rfm.empty or len(customers_rfm) < max(10, n_clusters + 2):
        raise ValueError("Insufficient customer records to perform K-Means segmentation.")

    n_clusters = int(np.clip(n_clusters, 2, 5))
    df = compute_rfm_scores(customers_rfm)

    # Log-transform skewed monetary & frequency values before scaling
    features = pd.DataFrame(
        {
            "recency": np.log1p(df["recency_days"].clip(lower=0)),
            "frequency": np.log1p(df["frequency"].clip(lower=0)),
            "monetary": np.log1p(df["monetary"].clip(lower=0)),
        }
    )
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(features)

    # Evaluate k = 2..6 (sample up to 2500 rows for fast, deterministic silhouette computation)
    sample_idx = None
    if len(X_scaled) > 2500:
        rng = np.random.default_rng(random_state)
        sample_idx = rng.choice(len(X_scaled), size=2500, replace=False)
        X_sil = X_scaled[sample_idx]
    else:
        X_sil = X_scaled

    k_eval = []
    for k_cand in range(2, 7):
        if k_cand >= len(df):
            break
        km = KMeans(n_clusters=k_cand, random_state=random_state, n_init=10)
        labels_cand = km.fit_predict(X_scaled)
        sil_labels = labels_cand[sample_idx] if sample_idx is not None else labels_cand
        sil = float(silhouette_score(X_sil, sil_labels)) if len(np.unique(sil_labels)) > 1 else 0.0
        k_eval.append(
            {
                "k": k_cand,
                "inertia": round(float(km.inertia_), 2),
                "silhouette_score": round(sil, 4),
            }
        )

    # Fit selected model
    model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    df["cluster_id"] = model.fit_predict(X_scaled)
    sel_labels = df["cluster_id"].to_numpy()[sample_idx] if sample_idx is not None else df["cluster_id"].to_numpy()
    selected_silhouette = float(silhouette_score(X_sil, sel_labels)) if len(np.unique(sel_labels)) > 1 else 0.0

    # Raw cluster profile for naming
    raw_profile = (
        df.groupby("cluster_id", as_index=False)
        .agg(
            recency_days=("recency_days", "mean"),
            frequency=("frequency", "mean"),
            monetary=("monetary", "mean"),
        )
    )
    cluster_name_map = _label_clusters_by_value(raw_profile, n_clusters)
    df["segment"] = df["cluster_id"].map(cluster_name_map)

    segment_summary = (
        df.groupby("segment", as_index=False)
        .agg(
            customers=("customer_unique_id", "count"),
            avg_recency_days=("recency_days", "mean"),
            avg_frequency=("frequency", "mean"),
            avg_monetary=("monetary", "mean"),
            total_revenue=("monetary", "sum"),
            avg_review_score=("avg_review_score", "mean"),
        )
    )
    total_cust = segment_summary["customers"].sum()
    total_rev = segment_summary["total_revenue"].sum()
    segment_summary["customer_share_pct"] = (100.0 * segment_summary["customers"] / max(1, total_cust)).round(2)
    segment_summary["revenue_share_pct"] = (100.0 * segment_summary["total_revenue"] / max(1e-6, total_rev)).round(2)
    segment_summary["action_plan"] = segment_summary["segment"].map(
        lambda s: SEGMENT_PROFILES.get(s, {}).get("action", "Monitor segment engagement.")
    )
    segment_summary["description"] = segment_summary["segment"].map(
        lambda s: SEGMENT_PROFILES.get(s, {}).get("description", "Customer cluster.")
    )
    segment_summary = segment_summary.sort_values("total_revenue", ascending=False).reset_index(drop=True)

    eval_info: Dict[str, Any] = {
        "n_clusters": n_clusters,
        "selected_silhouette": round(selected_silhouette, 4),
        "selected_inertia": round(float(model.inertia_), 2),
        "k_evaluation": pd.DataFrame(k_eval),
        "features_used": ["log1p(recency_days)", "log1p(frequency)", "log1p(monetary)"],
        "note": (
            f"Silhouette score is {selected_silhouette:.3f} (range -1 to 1; >0.25 indicates moderate separation, "
            ">0.50 indicates strong separation). Evaluates geometric cluster compactness on scaled RFM features."
        ),
    }
    return df, segment_summary, eval_info
