"""Deterministic synthetic Olist-schema dataset generator.

IMPORTANT: This module is ONLY used as a clearly labeled fallback when the real
Kaggle Olist CSV files are not present in `data/raw/`. Every dataset generated
here is explicitly tagged with `is_synthetic = True` and must never be presented
as real-world Olist findings.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from src.config import (
    BRAZIL_STATE_INFO,
    OLIST_REQUIRED_FILES,
    RAW_DATA_DIR,
    SYNTHETIC_END_DATE,
    SYNTHETIC_N_CUSTOMERS,
    SYNTHETIC_N_ORDERS,
    SYNTHETIC_SEED,
    SYNTHETIC_START_DATE,
)

logger = logging.getLogger(__name__)

# Category catalog: (portuguese_name, english_name, base_price_brl, price_sigma, weight_g)
CATEGORIES = [
    ("cama_mesa_banho", "bed_bath_table", 95.0, 0.50, 1400),
    ("beleza_saude", "health_beauty", 118.0, 0.55, 650),
    ("esporte_lazer", "sports_leisure", 132.0, 0.60, 1800),
    ("moveis_decoracao", "furniture_decor", 148.0, 0.65, 3200),
    ("informatica_acessorios", "computers_accessories", 165.0, 0.60, 900),
    ("utilidades_domesticas", "housewares", 105.0, 0.52, 1600),
    ("relogios_presentes", "watches_gifts", 215.0, 0.62, 420),
    ("telefonia", "telephony", 142.0, 0.58, 320),
    ("automotivo", "auto", 175.0, 0.65, 2400),
    ("brinquedos", "toys", 112.0, 0.50, 1100),
    ("cool_stuff", "cool_stuff", 155.0, 0.55, 1300),
    ("ferramentas_jardim", "garden_tools", 128.0, 0.58, 2200),
    ("perfumaria", "perfumery", 135.0, 0.50, 380),
    ("bebes", "baby", 122.0, 0.55, 1500),
    ("eletronicos", "electronics", 190.0, 0.68, 850),
    ("papelaria", "stationery", 68.0, 0.45, 700),
    ("moda_bolsas_e_acessorios", "fashion_bags_accessories", 88.0, 0.48, 520),
    ("pet_shop", "pet_shop", 98.0, 0.50, 1900),
]

CATEGORY_WEIGHTS = np.array(
    [
        0.115, 0.105, 0.088, 0.082, 0.078, 0.072, 0.068, 0.050, 0.048,
        0.046, 0.042, 0.040, 0.036, 0.032, 0.030, 0.025, 0.022, 0.021,
    ]
)
CATEGORY_WEIGHTS = CATEGORY_WEIGHTS / CATEGORY_WEIGHTS.sum()

# Realistic state distribution inspired by Brazilian population & e-commerce share
STATE_PROBS: Dict[str, float] = {
    "SP": 0.41, "RJ": 0.13, "MG": 0.115, "RS": 0.055, "PR": 0.050,
    "SC": 0.038, "BA": 0.034, "DF": 0.022, "ES": 0.020, "GO": 0.020,
    "PE": 0.017, "CE": 0.014, "PA": 0.010, "MT": 0.009, "MA": 0.008,
    "MS": 0.007, "PB": 0.006, "PI": 0.005, "RN": 0.005, "AL": 0.004,
    "SE": 0.004, "TO": 0.003, "RO": 0.003, "AM": 0.003, "AC": 0.002,
    "AP": 0.002, "RR": 0.002,
}

REGION_DELIVERY_BASE = {
    "Southeast": 8.0,
    "South": 11.5,
    "Center-West": 13.0,
    "Northeast": 17.5,
    "North": 22.0,
}

PAYMENT_TYPES = ["credit_card", "boleto", "voucher", "debit_card"]
PAYMENT_PROBS = [0.74, 0.19, 0.05, 0.02]


def _make_id(rng: np.random.Generator, prefix: str, n: int) -> list[str]:
    return [f"{prefix}_{i:08x}" for i in rng.integers(0, 0xFFFFFFFF, size=n)]


def generate_synthetic_olist_tables(
    n_customers: int = SYNTHETIC_N_CUSTOMERS,
    n_orders: int = SYNTHETIC_N_ORDERS,
    start_date: str = SYNTHETIC_START_DATE,
    end_date: str = SYNTHETIC_END_DATE,
    seed: int = SYNTHETIC_SEED,
) -> Dict[str, pd.DataFrame]:
    """Generate a coherent dictionary of synthetic DataFrames matching Olist's schema.

    Includes realistic seasonality (Black Friday Nov 2017 peak, Q4 growth),
    Pareto-weighted repeat buyers (producing rich repeat cohorts so RFM &
    retention charts are informative), regional delivery lag differences,
    review score correlations with delivery lateness, and a tiny controlled rate
    of missing/dirty records so the data-cleaning pipeline is meaningfully exercised.
    """
    rng = np.random.default_rng(seed)

    # 1. Category translation table
    category_translation = pd.DataFrame(
        [(pt, en) for pt, en, *_ in CATEGORIES],
        columns=["product_category_name", "product_category_name_english"],
    )

    # 2. Products catalog (450 SKUs)
    n_products = 450
    cat_indices = rng.choice(len(CATEGORIES), size=n_products, p=CATEGORY_WEIGHTS)
    product_ids = [f"prod_{i:06d}" for i in range(1, n_products + 1)]
    prod_rows = []
    prod_base_price = {}
    for pid, cidx in zip(product_ids, cat_indices):
        pt_name, _, base_p, sigma, base_w = CATEGORIES[cidx]
        price = float(np.clip(rng.lognormal(np.log(base_p), sigma), 15.0, 2400.0))
        prod_base_price[pid] = round(price, 2)
        prod_rows.append(
            {
                "product_id": pid,
                "product_category_name": pt_name,
                "product_name_lenght": int(rng.integers(24, 66)),
                "product_description_lenght": int(rng.integers(180, 1800)),
                "product_photos_qty": int(rng.integers(1, 7)),
                "product_weight_g": max(100, int(rng.normal(base_w, base_w * 0.25))),
                "product_length_cm": int(rng.integers(15, 70)),
                "product_height_cm": int(rng.integers(4, 45)),
                "product_width_cm": int(rng.integers(12, 55)),
            }
        )
    products = pd.DataFrame(prod_rows)
    # Inject ~2% missing categories to exercise missing-value handling
    miss_idx = rng.choice(len(products), size=max(1, int(0.02 * len(products))), replace=False)
    products.loc[miss_idx, "product_category_name"] = np.nan

    # 3. Sellers (120 sellers concentrated in Southeast/South)
    n_sellers = 120
    states = list(STATE_PROBS.keys())
    s_probs = np.array(list(STATE_PROBS.values()))
    s_probs = s_probs / s_probs.sum()
    seller_states = rng.choice(states, size=n_sellers, p=s_probs)
    sellers = pd.DataFrame(
        {
            "seller_id": [f"seller_{i:04d}" for i in range(1, n_sellers + 1)],
            "seller_zip_code_prefix": rng.integers(1000, 99999, size=n_sellers),
            "seller_city": [BRAZIL_STATE_INFO[st]["name"].lower() for st in seller_states],
            "seller_state": seller_states,
        }
    )

    # 4. Unique customer identities & order-level customer records
    unique_ids = [f"cust_u_{i:06d}" for i in range(1, n_customers + 1)]
    cust_states = rng.choice(states, size=n_customers, p=s_probs)
    cust_zips = rng.integers(1000, 99999, size=n_customers)
    cust_cities = [BRAZIL_STATE_INFO[st]["name"].lower() for st in cust_states]

    # Sample which unique customers place the `n_orders` orders (Pareto-like repeat behavior)
    # Reserve first 8% as loyal/high-frequency buyers, next 22% as occasional repeaters
    weights = np.ones(n_customers, dtype=float)
    n_vip = int(0.08 * n_customers)
    n_rep = int(0.22 * n_customers)
    weights[:n_vip] = 5.5
    weights[n_vip : n_vip + n_rep] = 2.2
    weights = weights / weights.sum()

    order_cust_idx = rng.choice(n_customers, size=n_orders, p=weights)
    order_ids = [f"ord_{i:06d}" for i in range(1, n_orders + 1)]
    customer_order_ids = [f"cust_{i:06d}" for i in range(1, n_orders + 1)]

    customers = pd.DataFrame(
        {
            "customer_id": customer_order_ids,
            "customer_unique_id": [unique_ids[i] for i in order_cust_idx],
            "customer_zip_code_prefix": [int(cust_zips[i]) for i in order_cust_idx],
            "customer_city": [cust_cities[i] for i in order_cust_idx],
            "customer_state": [cust_states[i] for i in order_cust_idx],
        }
    )

    # 5. Purchase timestamps with realistic growth trend + Black Friday spike
    date_range = pd.date_range(start=start_date, end=end_date, freq="D")
    n_days = len(date_range)
    t = np.linspace(0, 1, n_days)
    day_weights = 0.55 + 1.25 * t  # upward business growth
    # Add weekly pattern (higher Mon-Wed, slightly lower Sun)
    dow = date_range.day_of_week.to_numpy()
    day_weights *= np.where(dow == 6, 0.78, np.where(dow <= 2, 1.12, 1.0))
    # Black Friday 2017 surge (Nov 20-30, 2017)
    bf_mask = (date_range >= "2017-11-20") & (date_range <= "2017-11-30")
    day_weights[bf_mask] *= 2.8
    # Holiday bump Dec 2017 and May 2018 (Mother's Day Brazil)
    day_weights[(date_range >= "2017-12-01") & (date_range <= "2017-12-18")] *= 1.35
    day_weights[(date_range >= "2018-05-01") & (date_range <= "2018-05-14")] *= 1.32
    day_weights = day_weights / day_weights.sum()

    purchase_days = rng.choice(date_range, size=n_orders, p=day_weights)
    purchase_seconds = rng.integers(0, 86400, size=n_orders)
    purchase_ts = pd.to_datetime(purchase_days) + pd.to_timedelta(purchase_seconds, unit="s")

    # Order statuses (predominantly delivered, matching Olist distribution)
    statuses = ["delivered", "shipped", "canceled", "unavailable", "invoiced", "processing"]
    status_probs = [0.955, 0.014, 0.009, 0.008, 0.007, 0.007]
    order_status = rng.choice(statuses, size=n_orders, p=status_probs)

    order_rows = []
    review_rows = []
    for i in range(n_orders):
        oid = order_ids[i]
        cid = customer_order_ids[i]
        st = order_status[i]
        p_ts = purchase_ts[i]
        state = customers.iloc[i]["customer_state"]
        region = BRAZIL_STATE_INFO[state]["region"]
        base_days = REGION_DELIVERY_BASE[region]

        approved_ts = p_ts + pd.Timedelta(hours=float(np.clip(rng.exponential(6.0), 0.2, 72.0)))
        est_days = int(np.clip(rng.normal(base_days + 10.5, 4.0), 12, 48))
        est_ts = (p_ts + pd.Timedelta(days=est_days)).normalize()

        carrier_ts = pd.NaT
        delivered_ts = pd.NaT
        delivery_delay = np.nan
        if st in ("delivered", "shipped"):
            carrier_ts = approved_ts + pd.Timedelta(days=float(np.clip(rng.gamma(2.0, 1.3), 0.3, 12.0)))
        if st == "delivered":
            actual_days = float(np.clip(rng.gamma(3.8, base_days / 3.8), 2.0, 58.0))
            delivered_ts = p_ts + pd.Timedelta(days=actual_days)
            delivery_delay = (delivered_ts - est_ts).total_seconds() / 86400.0
        elif st == "canceled":
            approved_ts = pd.NaT if rng.random() < 0.3 else approved_ts

        order_rows.append(
            {
                "order_id": oid,
                "customer_id": cid,
                "order_status": st,
                "order_purchase_timestamp": p_ts,
                "order_approved_at": approved_ts,
                "order_delivered_carrier_date": carrier_ts,
                "order_delivered_customer_date": delivered_ts,
                "order_estimated_delivery_date": est_ts,
            }
        )

        # Review score strongly correlated with delivery delay
        if st == "canceled" or st == "unavailable":
            score_probs = [0.65, 0.15, 0.10, 0.05, 0.05]
        elif pd.notna(delivery_delay) and delivery_delay > 7:
            score_probs = [0.52, 0.18, 0.14, 0.09, 0.07]
        elif pd.notna(delivery_delay) and delivery_delay > 0:
            score_probs = [0.28, 0.16, 0.20, 0.18, 0.18]
        else:
            score_probs = [0.04, 0.03, 0.07, 0.20, 0.66]

        score = int(rng.choice([1, 2, 3, 4, 5], p=score_probs))
        rev_created = (delivered_ts if pd.notna(delivered_ts) else p_ts + pd.Timedelta(days=10)) + pd.Timedelta(
            days=float(rng.uniform(0.2, 4.0))
        )
        review_rows.append(
            {
                "review_id": f"rev_{i+1:06d}",
                "order_id": oid,
                "review_score": score,
                "review_comment_title": "" if score >= 4 else ("Late delivery" if pd.notna(delivery_delay) and delivery_delay > 0 else "Product issue"),
                "review_comment_message": "" if rng.random() < 0.65 else (
                    "Great product and fast shipping!" if score >= 4 else "Delivery took longer than expected."
                ),
                "review_creation_date": rev_created,
                "review_answer_timestamp": rev_created + pd.Timedelta(hours=float(rng.uniform(2, 48))),
            }
        )

    orders = pd.DataFrame(order_rows)
    reviews = pd.DataFrame(review_rows)

    # 6. Order items (1 to 3 items per order; skewed toward 1)
    # Weight product popularity with Zipf-like skew so top products clearly stand out
    prod_weights = 1.0 / (np.arange(1, n_products + 1) ** 0.85)
    prod_weights = prod_weights / prod_weights.sum()
    seller_ids = sellers["seller_id"].to_numpy()
    item_rows = []
    payment_rows = []

    for i in range(n_orders):
        oid = order_ids[i]
        state = customers.iloc[i]["customer_state"]
        region = BRAZIL_STATE_INFO[state]["region"]
        freight_mult = {
            "Southeast": 0.9, "South": 1.15, "Center-West": 1.25, "Northeast": 1.55, "North": 1.85
        }[region]
        n_items = int(rng.choice([1, 2, 3, 4], p=[0.83, 0.12, 0.035, 0.015]))
        chosen_prods = rng.choice(product_ids, size=n_items, p=prod_weights)
        chosen_seller = rng.choice(seller_ids)
        order_total = 0.0
        for item_seq, pid in enumerate(chosen_prods, start=1):
            price = round(float(prod_base_price[pid] * rng.uniform(0.92, 1.08)), 2)
            freight = round(float(np.clip(rng.normal(17.5 * freight_mult, 6.0), 7.5, 115.0)), 2)
            order_total += price + freight
            item_rows.append(
                {
                    "order_id": oid,
                    "order_item_id": item_seq,
                    "product_id": pid,
                    "seller_id": chosen_seller,
                    "shipping_limit_date": orders.iloc[i]["order_purchase_timestamp"] + pd.Timedelta(days=6),
                    "price": price,
                    "freight_value": freight,
                }
            )

        # Payments (occasionally split across voucher + credit_card)
        ptype = rng.choice(PAYMENT_TYPES, p=PAYMENT_PROBS)
        if ptype == "voucher" and rng.random() < 0.55:
            voucher_amt = round(min(order_total * 0.45, float(rng.uniform(20, 90))), 2)
            rem_amt = round(max(0.0, order_total - voucher_amt), 2)
            payment_rows.append(
                {
                    "order_id": oid,
                    "payment_sequential": 1,
                    "payment_type": "voucher",
                    "payment_installments": 1,
                    "payment_value": voucher_amt,
                }
            )
            payment_rows.append(
                {
                    "order_id": oid,
                    "payment_sequential": 2,
                    "payment_type": "credit_card",
                    "payment_installments": int(rng.choice([1, 2, 3, 6], p=[0.4, 0.25, 0.2, 0.15])),
                    "payment_value": rem_amt,
                }
            )
        else:
            installments = (
                int(rng.choice([1, 2, 3, 4, 5, 6, 8, 10], p=[0.30, 0.14, 0.14, 0.10, 0.08, 0.10, 0.06, 0.08]))
                if ptype == "credit_card"
                else 1
            )
            payment_rows.append(
                {
                    "order_id": oid,
                    "payment_sequential": 1,
                    "payment_type": ptype,
                    "payment_installments": installments,
                    "payment_value": round(order_total, 2),
                }
            )

    order_items = pd.DataFrame(item_rows)
    payments = pd.DataFrame(payment_rows)

    # 7. Geolocation table (compact state-centroid lookup)
    geo_rows = []
    for st, info in BRAZIL_STATE_INFO.items():
        geo_rows.append(
            {
                "geolocation_zip_code_prefix": int(rng.integers(1000, 99999)),
                "geolocation_lat": info["lat"] + float(rng.normal(0, 0.25)),
                "geolocation_lng": info["lon"] + float(rng.normal(0, 0.25)),
                "geolocation_city": info["name"].lower(),
                "geolocation_state": st,
            }
        )
    geolocation = pd.DataFrame(geo_rows)

    # Inject a small controlled duplicate row in orders & reviews to verify deduplication
    orders = pd.concat([orders, orders.iloc[[0, 1]]], ignore_index=True)
    reviews = pd.concat([reviews, reviews.iloc[[0]]], ignore_index=True)

    logger.info(
        "Generated SYNTHETIC Olist-schema dataset: %d orders, %d items, %d customers.",
        len(orders),
        len(order_items),
        n_customers,
    )
    return {
        "orders": orders,
        "order_items": order_items,
        "customers": customers,
        "products": products,
        "payments": payments,
        "reviews": reviews,
        "sellers": sellers,
        "geolocation": geolocation,
        "category_translation": category_translation,
    }


def save_synthetic_csvs(output_dir: Path = RAW_DATA_DIR) -> None:
    """Persist synthetic Olist CSVs to disk (only if explicitly invoked)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    tables = generate_synthetic_olist_tables()
    for key, filename in OLIST_REQUIRED_FILES.items():
        tables[key].to_csv(output_dir / filename, index=False)
