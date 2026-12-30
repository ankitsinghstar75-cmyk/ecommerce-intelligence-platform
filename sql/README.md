# SQL Analytics Reference

All business queries live in [`analytics_queries.sql`](analytics_queries.sql) and run against the normalized + analytical SQLite database (`data/processed/ecommerce_olist.db`).

## Database Tables

| Table | Granularity | Purpose |
|---|---|---|
| `orders` | 1 row / order | Order lifecycle timestamps and status |
| `order_items` | 1 row / line item | SKU price, freight value, and seller link |
| `customers` | 1 row / order-customer key | Maps `customer_id` to persistent `customer_unique_id` and geography |
| `products` | 1 row / product | Product dimensions, category (PT & EN) |
| `payments` | 1 row / payment split | Payment method, installments, amount |
| `reviews` | 1 row / review | Customer rating (1-5) and comments |
| `sellers` | 1 row / seller | Seller geographic metadata |
| `orders_master` | 1 row / order (denormalized) | Pre-joined analytical fact table with engineered KPIs |
| `order_items_enriched` | 1 row / item (denormalized) | Item-level table enriched with English categories and order status |
| `customers_rfm` | 1 row / unique customer | Aggregated Recency, Frequency, Monetary, LTV, and region |

## Query Catalog

1. **`executive_kpis`** — Headline business metrics (total revenue, orders, AOV, customers, avg review, avg delivery time, late delivery rate).
2. **`monthly_sales_trends`** — Month-by-month revenue, order count, unique buyers, AOV, and freight totals for seasonality and growth analysis.
3. **`top_10_products`** — Highest-revenue SKUs with units sold, average price, and customer rating.
4. **`top_categories`** — Category contribution matrix with revenue share %, freight totals, and review scores.
5. **`customer_distribution_by_region`** — Customer and revenue concentration across Brazil's 5 macro-regions.
6. **`state_wise_sales`** — State-level revenue, customer volume, delivery speed, and lateness percentages.
7. **`payment_method_analysis`** — Credit card, boleto, voucher, and debit card share plus average installment count.
8. **`order_status_breakdown`** — Operational funnel showing delivered vs. shipped, canceled, and unavailable orders.
9. **`delivery_performance_by_region`** — Actual vs. estimated delivery days and delay impact per region.
10. **`repeat_customer_analysis`** — Revenue and LTV comparison between one-time buyers and repeat customers.
11. **`monthly_new_vs_returning`** — Acquisition vs. retention mix by month.
12. **`review_score_vs_delivery`** — Measures how delivery delays directly degrade customer satisfaction and 1–2 star review rates.
