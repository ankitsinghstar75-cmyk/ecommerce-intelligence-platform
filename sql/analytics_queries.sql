-- =============================================================================
-- E-COMMERCE SALES & CUSTOMER INTELLIGENCE PLATFORM
-- Analytical SQL Queries (SQLite compatible)
-- Each query is preceded by `-- @name: <key>` so the Python SQL engine
-- can parse, execute, and expose every query cleanly.
-- =============================================================================

-- @name: executive_kpis
-- Purpose: Core headline KPIs for valid (non-canceled, non-unavailable) orders.
SELECT
    ROUND(SUM(order_revenue), 2) AS total_revenue,
    COUNT(DISTINCT order_id) AS total_orders,
    ROUND(AVG(order_revenue), 2) AS avg_order_value,
    COUNT(DISTINCT customer_unique_id) AS total_customers,
    ROUND(AVG(review_score), 2) AS avg_review_score,
    ROUND(AVG(delivery_days), 2) AS avg_delivery_days,
    ROUND(
        100.0 * SUM(CASE WHEN is_late_delivery = 1 THEN 1 ELSE 0 END)
        / NULLIF(SUM(CASE WHEN order_delivered_customer_date IS NOT NULL THEN 1 ELSE 0 END), 0),
        2
    ) AS late_delivery_pct
FROM orders_master
WHERE is_valid_sale = 1;

-- @name: monthly_sales_trends
-- Purpose: Monthly revenue, order volume, unique buyers, and AOV for trend tracking.
SELECT
    purchase_month,
    COUNT(DISTINCT order_id) AS orders,
    COUNT(DISTINCT customer_unique_id) AS unique_customers,
    ROUND(SUM(order_revenue), 2) AS revenue,
    ROUND(AVG(order_revenue), 2) AS avg_order_value,
    ROUND(SUM(freight_total), 2) AS freight_revenue
FROM orders_master
WHERE is_valid_sale = 1
GROUP BY purchase_month
ORDER BY purchase_month ASC;

-- @name: top_10_products
-- Purpose: Top 10 best-selling products ranked by item revenue.
SELECT
    product_id,
    category_english,
    COUNT(*) AS units_sold,
    COUNT(DISTINCT order_id) AS order_count,
    ROUND(SUM(price), 2) AS product_revenue,
    ROUND(AVG(price), 2) AS avg_unit_price,
    ROUND(AVG(review_score), 2) AS avg_review_score
FROM order_items_enriched
WHERE is_valid_sale = 1
GROUP BY product_id, category_english
ORDER BY product_revenue DESC
LIMIT 10;

-- @name: top_categories
-- Purpose: Product category revenue contribution, volume, freight ratio, and rating.
SELECT
    category_english,
    COUNT(*) AS units_sold,
    COUNT(DISTINCT order_id) AS orders,
    ROUND(SUM(price), 2) AS revenue,
    ROUND(SUM(freight_value), 2) AS freight_total,
    ROUND(AVG(price), 2) AS avg_price,
    ROUND(
        100.0 * SUM(price) / NULLIF((SELECT SUM(price) FROM order_items_enriched WHERE is_valid_sale = 1), 0),
        2
    ) AS revenue_share_pct,
    ROUND(AVG(review_score), 2) AS avg_review_score
FROM order_items_enriched
WHERE is_valid_sale = 1
GROUP BY category_english
ORDER BY revenue DESC;

-- @name: customer_distribution_by_region
-- Purpose: Geographic distribution of customers, orders, and revenue by Brazilian macro-region.
SELECT
    region,
    COUNT(DISTINCT customer_unique_id) AS unique_customers,
    COUNT(DISTINCT order_id) AS total_orders,
    ROUND(SUM(order_revenue), 2) AS total_revenue,
    ROUND(AVG(order_revenue), 2) AS avg_order_value,
    ROUND(
        100.0 * COUNT(DISTINCT customer_unique_id)
        / NULLIF((SELECT COUNT(DISTINCT customer_unique_id) FROM orders_master WHERE is_valid_sale = 1), 0),
        2
    ) AS customer_share_pct
FROM orders_master
WHERE is_valid_sale = 1
GROUP BY region
ORDER BY total_revenue DESC;

-- @name: state_wise_sales
-- Purpose: State-level sales, customer count, average delivery time, and late rate.
SELECT
    customer_state AS state,
    state_name,
    region,
    COUNT(DISTINCT customer_unique_id) AS unique_customers,
    COUNT(DISTINCT order_id) AS total_orders,
    ROUND(SUM(order_revenue), 2) AS total_revenue,
    ROUND(AVG(order_revenue), 2) AS avg_order_value,
    ROUND(AVG(delivery_days), 2) AS avg_delivery_days,
    ROUND(
        100.0 * SUM(CASE WHEN is_late_delivery = 1 THEN 1 ELSE 0 END)
        / NULLIF(SUM(CASE WHEN order_delivered_customer_date IS NOT NULL THEN 1 ELSE 0 END), 0),
        2
    ) AS late_delivery_pct,
    ROUND(AVG(review_score), 2) AS avg_review_score
FROM orders_master
WHERE is_valid_sale = 1
GROUP BY customer_state, state_name, region
ORDER BY total_revenue DESC;

-- @name: payment_method_analysis
-- Purpose: Revenue, transaction count, share, and average installments by payment type.
SELECT
    p.payment_type,
    COUNT(*) AS transactions,
    COUNT(DISTINCT p.order_id) AS orders,
    ROUND(SUM(p.payment_value), 2) AS total_payment_value,
    ROUND(AVG(p.payment_value), 2) AS avg_payment_value,
    ROUND(AVG(p.payment_installments), 2) AS avg_installments,
    ROUND(
        100.0 * SUM(p.payment_value)
        / NULLIF((SELECT SUM(payment_value) FROM payments), 0),
        2
    ) AS payment_share_pct
FROM payments p
JOIN orders o ON o.order_id = p.order_id
WHERE o.order_status NOT IN ('canceled', 'unavailable')
GROUP BY p.payment_type
ORDER BY total_payment_value DESC;

-- @name: order_status_breakdown
-- Purpose: Operational order funnel across all order statuses.
SELECT
    order_status,
    COUNT(DISTINCT order_id) AS order_count,
    ROUND(
        100.0 * COUNT(DISTINCT order_id) / NULLIF((SELECT COUNT(DISTINCT order_id) FROM orders_master), 0),
        2
    ) AS order_share_pct,
    ROUND(SUM(order_revenue), 2) AS total_value
FROM orders_master
GROUP BY order_status
ORDER BY order_count DESC;

-- @name: delivery_performance_by_region
-- Purpose: Compare actual vs. estimated delivery times, lateness rate, and review impact per region.
SELECT
    region,
    COUNT(DISTINCT order_id) AS delivered_orders,
    ROUND(AVG(delivery_days), 2) AS avg_actual_days,
    ROUND(AVG(estimated_days), 2) AS avg_estimated_days,
    ROUND(AVG(delivery_delay_days), 2) AS avg_delay_days,
    SUM(CASE WHEN is_late_delivery = 1 THEN 1 ELSE 0 END) AS late_orders,
    ROUND(
        100.0 * SUM(CASE WHEN is_late_delivery = 1 THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0),
        2
    ) AS late_rate_pct,
    ROUND(AVG(review_score), 2) AS avg_review_score
FROM orders_master
WHERE order_status = 'delivered'
  AND order_delivered_customer_date IS NOT NULL
GROUP BY region
ORDER BY late_rate_pct DESC;

-- @name: repeat_customer_analysis
-- Purpose: Compare one-time vs. repeat customers on count, order volume, spend, and AOV.
SELECT
    CASE WHEN frequency > 1 THEN 'Repeat Customer (2+ orders)' ELSE 'One-Time Customer (1 order)' END AS customer_group,
    COUNT(*) AS customer_count,
    ROUND(
        100.0 * COUNT(*) / NULLIF((SELECT COUNT(*) FROM customers_rfm), 0),
        2
    ) AS customer_share_pct,
    SUM(frequency) AS total_orders,
    ROUND(SUM(monetary), 2) AS total_revenue,
    ROUND(
        100.0 * SUM(monetary) / NULLIF((SELECT SUM(monetary) FROM customers_rfm), 0),
        2
    ) AS revenue_share_pct,
    ROUND(AVG(monetary), 2) AS avg_customer_ltv,
    ROUND(AVG(avg_order_value), 2) AS avg_order_value,
    ROUND(AVG(avg_review_score), 2) AS avg_review_score
FROM customers_rfm
GROUP BY customer_group
ORDER BY avg_customer_ltv DESC;

-- @name: monthly_new_vs_returning
-- Purpose: Monthly breakdown of revenue and orders generated by new vs. returning customers.
SELECT
    purchase_month,
    customer_type,
    COUNT(DISTINCT customer_unique_id) AS customers,
    COUNT(DISTINCT order_id) AS orders,
    ROUND(SUM(order_revenue), 2) AS revenue
FROM orders_master
WHERE is_valid_sale = 1
GROUP BY purchase_month, customer_type
ORDER BY purchase_month ASC, customer_type ASC;

-- @name: review_score_vs_delivery
-- Purpose: Quantify customer satisfaction sensitivity to on-time vs. late deliveries.
SELECT
    CASE
        WHEN delivery_delay_days IS NULL THEN 'Not Delivered'
        WHEN delivery_delay_days <= -5 THEN '5+ Days Early'
        WHEN delivery_delay_days <= 0 THEN 'On Time (0-5d Early)'
        WHEN delivery_delay_days <= 5 THEN '1-5 Days Late'
        ELSE '5+ Days Late'
    END AS delivery_bucket,
    COUNT(DISTINCT order_id) AS orders,
    ROUND(AVG(review_score), 2) AS avg_review_score,
    ROUND(
        100.0 * SUM(CASE WHEN review_score <= 2 THEN 1 ELSE 0 END)
        / NULLIF(COUNT(review_score), 0),
        2
    ) AS negative_review_pct
FROM orders_master
WHERE order_status = 'delivered'
GROUP BY delivery_bucket
ORDER BY avg_review_score DESC;
