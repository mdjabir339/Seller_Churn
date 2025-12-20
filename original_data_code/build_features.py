import pandas as pd
import numpy as np
import duckdb
from pathlib import Path

# === YOUR FOLDER ===
DATA_DIR = Path(r"C:\Users\mdjab\Downloads\Master_Thesis\seller-churn")

SNAPSHOT_MONTH = "2018-06-01"   # choose your snapshot
CHURN_INACTIVITY_DAYS = 90      # 60/90/120 are common

con = duckdb.connect()

# --- Register CSVs (standard Olist filenames) ---
orders = str(DATA_DIR / "olist_orders_dataset.csv")
order_items = str(DATA_DIR / "olist_order_items_dataset.csv")
order_reviews = str(DATA_DIR / "olist_order_reviews_dataset.csv")
sellers = str(DATA_DIR / "olist_sellers_dataset.csv")

# If a file name differs, rename it or change here.

con.execute(f"""
CREATE OR REPLACE TABLE orders AS
SELECT
  order_id,
  customer_id,
  order_status,
  CAST(order_purchase_timestamp AS TIMESTAMP) AS order_purchase_ts,
  CAST(order_approved_at AS TIMESTAMP) AS order_approved_ts,
  CAST(order_delivered_carrier_date AS TIMESTAMP) AS order_delivered_carrier_ts,
  CAST(order_delivered_customer_date AS TIMESTAMP) AS order_delivered_customer_ts,
  CAST(order_estimated_delivery_date AS TIMESTAMP) AS order_estimated_delivery_ts
FROM read_csv_auto('{orders}', header=True);
""")

con.execute(f"""
CREATE OR REPLACE TABLE order_items AS
SELECT
  order_id,
  order_item_id,
  product_id,
  seller_id,
  price::DOUBLE AS price,
  freight_value::DOUBLE AS freight_value
FROM read_csv_auto('{order_items}', header=True);
""")

con.execute(f"""
CREATE OR REPLACE TABLE order_reviews AS
SELECT
  order_id,
  review_score::INT AS review_score
FROM read_csv_auto('{order_reviews}', header=True);
""")

con.execute(f"""
CREATE OR REPLACE TABLE sellers AS
SELECT
  seller_id, seller_city, seller_state
FROM read_csv_auto('{sellers}', header=True);
""")

# --- Seller-month aggregates ---
con.execute("""
CREATE OR REPLACE TABLE oi AS
SELECT
  oi.seller_id,
  DATE_TRUNC('month', o.order_purchase_ts) AS order_month,
  SUM(oi.price + oi.freight_value) AS gmv,
  COUNT(*) AS items,
  COUNT(DISTINCT o.customer_id) AS unique_buyers
FROM order_items oi
JOIN orders o USING(order_id)
WHERE o.order_purchase_ts IS NOT NULL
GROUP BY 1,2;
""")

con.execute("""
CREATE OR REPLACE TABLE rev AS
SELECT
  oi.seller_id,
  DATE_TRUNC('month', o.order_purchase_ts) AS order_month,
  AVG(r.review_score) AS avg_review,
  AVG(CASE WHEN r.review_score IN (1,2) THEN 1 ELSE 0 END) AS share_bad,
  AVG(CASE WHEN r.review_score = 5 THEN 1 ELSE 0 END) AS share_five
FROM order_reviews r
JOIN orders o USING(order_id)
JOIN order_items oi USING(order_id)
WHERE o.order_purchase_ts IS NOT NULL
GROUP BY 1,2;
""")

con.execute("""
CREATE OR REPLACE TABLE del AS
SELECT
  oi.seller_id,
  DATE_TRUNC('month', o.order_purchase_ts) AS order_month,
  AVG(CASE WHEN o.order_delivered_customer_ts > o.order_estimated_delivery_ts THEN 1 ELSE 0 END) AS late_rate,
  AVG(DATE_DIFF('day', o.order_estimated_delivery_ts, o.order_delivered_customer_ts)) AS avg_late_days
FROM orders o
JOIN order_items oi USING(order_id)
WHERE o.order_purchase_ts IS NOT NULL AND o.order_delivered_customer_ts IS NOT NULL
GROUP BY 1,2;
""")

con.execute("""
CREATE OR REPLACE TABLE cxl AS
SELECT
  oi.seller_id,
  DATE_TRUNC('month', o.order_purchase_ts) AS order_month,
  AVG(CASE WHEN o.order_status IN ('canceled','unavailable') THEN 1 ELSE 0 END) AS cancel_rate
FROM orders o
JOIN order_items oi USING(order_id)
WHERE o.order_purchase_ts IS NOT NULL
GROUP BY 1,2;
""")

con.execute("""
CREATE OR REPLACE TABLE repeat_rate AS
WITH base AS (
  SELECT
    oi.seller_id,
    o.customer_id,
    DATE_TRUNC('month', o.order_purchase_ts) AS order_month,
    MIN(o.order_purchase_ts) OVER (PARTITION BY oi.seller_id, o.customer_id) AS first_buy_ts
  FROM order_items oi
  JOIN orders o USING(order_id)
  WHERE o.order_purchase_ts IS NOT NULL
)
SELECT
  seller_id,
  order_month,
  AVG(CASE WHEN first_buy_ts < order_month THEN 1 ELSE 0 END) AS repeat_buyer_rate
FROM base
GROUP BY 1,2;
""")

con.execute("""
CREATE OR REPLACE TABLE seller_month AS
SELECT
  m.seller_id,
  m.order_month,
  COALESCE(m.gmv,0) AS gmv,
  COALESCE(m.items,0) AS items,
  COALESCE(m.unique_buyers,0) AS unique_buyers,
  r.avg_review, r.share_bad, r.share_five,
  d.late_rate, d.avg_late_days,
  c.cancel_rate,
  rr.repeat_buyer_rate
FROM oi m
LEFT JOIN rev r USING (seller_id, order_month)
LEFT JOIN del d USING (seller_id, order_month)
LEFT JOIN cxl c USING (seller_id, order_month)
LEFT JOIN repeat_rate rr USING (seller_id, order_month);
""")

# --- Pull to pandas & compute indices at snapshot t ---
t = pd.Timestamp(SNAPSHOT_MONTH)

seller_month = con.execute("SELECT * FROM seller_month").df()
hist = (seller_month[seller_month["order_month"] <= t]
        .groupby("seller_id")
        .agg({
            "gmv":"sum",
            "items":"sum",
            "unique_buyers":"sum",
            "repeat_buyer_rate":"mean",
            "avg_review":"mean",
            "share_bad":"mean",
            "share_five":"mean",
            "late_rate":"mean",
            "avg_late_days":"mean",
            "cancel_rate":"mean",
        }))

# tenure (months since first sale up to t)
first_month = (seller_month
               .groupby("seller_id")["order_month"]
               .min()
               .to_frame("first_month"))
hist = hist.join(first_month, how="left")
hist["tenure_months"] = ((t - hist["first_month"]).dt.days / 30).clip(lower=0).fillna(0)

def z(s):
    return (s - s.mean()) / (s.std(ddof=0) + 1e-9)

def minmax01(s):
    return (s - s.min()) / (s.max() - s.min() + 1e-9)

# Indices → 1–10 scales
pv_raw  = z(hist["gmv"].fillna(0)) + z(hist["unique_buyers"].fillna(0)) + z(hist["repeat_buyer_rate"].fillna(0)) - z(hist["cancel_rate"].fillna(0))
us_raw  = -z(hist["late_rate"].fillna(0)) - z(hist["avg_late_days"].fillna(0)) - z(hist["cancel_rate"].fillna(0))
sat_raw =  z(hist["avg_review"].fillna(0)) + z(hist["share_five"].fillna(0)) - z(hist["share_bad"].fillna(0))

hist["perceived_value"]    = 1 + 9 * minmax01(pv_raw)
hist["platform_usability"] = 1 + 9 * minmax01(us_raw)
hist["satisfaction"]       = 1 + 9 * minmax01(sat_raw)

# --- Churn label: no orders for >= 90 days after end of t ---
orders_df = con.execute("""
SELECT o.order_id, o.customer_id, oi.seller_id, o.order_purchase_ts
FROM orders o
JOIN order_items oi USING(order_id)
WHERE o.order_purchase_ts IS NOT NULL
""").df()

after_t = (orders_df[orders_df["order_purchase_ts"] > t]
           .groupby("seller_id")["order_purchase_ts"]
           .min()
           .rename("first_after_t"))

label = hist.join(after_t, how="left")
month_end = (t + pd.offsets.MonthEnd(1))
label["churn_90d"] = label["first_after_t"].isna() | ((label["first_after_t"] - month_end).dt.days > CHURN_INACTIVITY_DAYS)
label["churn_90d"] = label["churn_90d"].astype(int)

final = label.reset_index()[[
    "seller_id",
    "perceived_value","platform_usability","satisfaction",
    "gmv","unique_buyers","repeat_buyer_rate","late_rate","avg_late_days","cancel_rate","tenure_months",
    "churn_90d"
]]

out = DATA_DIR / "seller_features.csv"
final.to_csv(out, index=False)
print(f"Saved {out} with {len(final)} rows.")
