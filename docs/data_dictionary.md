# Data dictionary (processed tables)

| File | Grain | Key columns |
|---|---|---|
| customers_clean.csv | one row per order's customer record | customer_id (per order), customer_unique_id (real person), zip prefix (5-digit text), city (Title Case), state (upper) |
| orders_clean.csv | one row per order | order_status, purchase/approval/delivery timestamps, delivery_days, delivered_late |
| order_items_clean.csv | one row per item sold | price, freight_value, item_total (price + freight), freight_ratio (freight / price) |
| products_clean.csv | one row per product | product_category_name_english, weight, dimensions, photos |
| payments_clean.csv / reviews_clean.csv | payment / review per order | payment_type, payment_value; review_score (1-5) |
| master_order_items.csv | one row per item, delivered orders | all of the above joined, plus year_month, week_start, month, weekday |
| weekly_category_panel.csv | category x week | units, avg_price, revenue, orders |
| price_elasticity_by_category.csv | category | elasticity, p_value, r_squared, n_weeks, demand_type, suggested_action |
| rfm_customers.csv | customer_unique_id | recency_days, frequency, monetary, R, F, M, segment |
| category_summary.csv | category | units, revenue, avg/median price, freight ratio, revenue_share |
| state_summary.csv | customer state | orders, revenue, avg_price, avg_freight, avg_delivery_days |

## Cleaning rules
- Customers: zero-padded zip to 5 digits, trimmed/standardised text, deduplicated on customer_id.
- Orders: dates parsed, rows without purchase time dropped; only `delivered` orders enter the master table.
- Items: price must be > 0, freight >= 0.
- Products: missing category set to `unknown`; "lenght" column typos renamed; zero weights/dimensions set to NaN.
- Reviews: one review per order (latest).
- Elasticity: categories need 30+ weeks with 3+ units sold.
