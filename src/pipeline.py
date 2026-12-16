"""
Olist E-commerce Pricing Strategy: data cleaning and analysis-prep pipeline.

Run from the project root:
    python src/pipeline.py

Reads raw Olist CSVs from data/raw/ and writes analysis-ready tables to
data/processed/. Missing optional files are skipped with a warning, so the
customers table can be cleaned on its own.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"

FILES = {
    "customers": "olist_customers_dataset.csv",
    "orders": "olist_orders_dataset.csv",
    "items": "olist_order_items_dataset.csv",
    "products": "olist_products_dataset.csv",
    "translation": "product_category_name_translation.csv",
    "payments": "olist_order_payments_dataset.csv",
    "reviews": "olist_order_reviews_dataset.csv",
}


def load(name, raw_dir=RAW, **kwargs):
    path = Path(raw_dir) / FILES[name]
    if not path.exists():
        print(f"[skip] {path.name} not found")
        return None
    return pd.read_csv(path, **kwargs)


# --------------------------------------------------------------------------
# Cleaning functions (one per table)
# --------------------------------------------------------------------------
def clean_customers(df):
    df = df.copy()
    df = df.drop_duplicates(subset="customer_id")
    df["customer_zip_code_prefix"] = (
        df["customer_zip_code_prefix"].astype(str).str.zfill(5)
    )
    df["customer_city"] = df["customer_city"].str.strip().str.title()
    df["customer_state"] = df["customer_state"].str.strip().str.upper()
    return df.reset_index(drop=True)


def clean_orders(df):
    df = df.copy()
    df = df.drop_duplicates(subset="order_id")
    date_cols = [
        "order_purchase_timestamp", "order_approved_at",
        "order_delivered_carrier_date", "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]
    for c in date_cols:
        df[c] = pd.to_datetime(df[c], errors="coerce")
    df = df.dropna(subset=["order_purchase_timestamp"])
    df["order_status"] = df["order_status"].str.strip().str.lower()
    df["delivery_days"] = (
        df["order_delivered_customer_date"] - df["order_purchase_timestamp"]
    ).dt.days
    df["delivered_late"] = (
        df["order_delivered_customer_date"] > df["order_estimated_delivery_date"]
    )
    return df.reset_index(drop=True)


def clean_items(df):
    df = df.copy()
    df = df.drop_duplicates(subset=["order_id", "order_item_id"])
    df["shipping_limit_date"] = pd.to_datetime(df["shipping_limit_date"], errors="coerce")
    df = df.dropna(subset=["price", "freight_value"])
    df = df[(df["price"] > 0) & (df["freight_value"] >= 0)]
    df["item_total"] = df["price"] + df["freight_value"]
    df["freight_ratio"] = df["freight_value"] / df["price"]
    return df.reset_index(drop=True)


def clean_products(df, translation=None):
    df = df.copy()
    # the raw file has a known typo: "lenght"
    df = df.rename(columns={
        "product_name_lenght": "product_name_length",
        "product_description_lenght": "product_description_length",
    })
    df = df.drop_duplicates(subset="product_id")
    df["product_category_name"] = df["product_category_name"].fillna("unknown")
    if translation is not None:
        tr = translation.drop_duplicates(subset="product_category_name")
        df = df.merge(tr, on="product_category_name", how="left")
        df["product_category_name_english"] = (
            df["product_category_name_english"].fillna(df["product_category_name"])
        )
    else:
        df["product_category_name_english"] = df["product_category_name"]
    dims = ["product_weight_g", "product_length_cm", "product_height_cm", "product_width_cm"]
    for c in dims:
        if c in df.columns:
            df.loc[df[c] <= 0, c] = np.nan
    return df.reset_index(drop=True)


def clean_payments(df):
    df = df.copy()
    df = df[df["payment_value"] >= 0]
    df = df[df["payment_type"] != "not_defined"]
    return df.reset_index(drop=True)


def clean_reviews(df):
    df = df.copy()
    df = df.drop_duplicates(subset="review_id")
    df = df[df["review_score"].between(1, 5)]
    # keep one review per order (the latest)
    df["review_creation_date"] = pd.to_datetime(df["review_creation_date"], errors="coerce")
    df = df.sort_values("review_creation_date").drop_duplicates("order_id", keep="last")
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------
# Master table
# --------------------------------------------------------------------------
def build_master(items, orders, customers, products, reviews=None):
    """One row per order item, delivered orders only."""
    delivered = orders[orders["order_status"] == "delivered"]
    m = (
        items
        .merge(delivered, on="order_id", how="inner")
        .merge(customers, on="customer_id", how="left")
        .merge(
            products[["product_id", "product_category_name_english",
                      "product_weight_g", "product_photos_qty"]],
            on="product_id", how="left",
        )
    )
    if reviews is not None:
        m = m.merge(reviews[["order_id", "review_score"]], on="order_id", how="left")
    ts = m["order_purchase_timestamp"]
    m["order_date"] = ts.dt.normalize()
    m["year_month"] = ts.dt.to_period("M").astype(str)
    m["week_start"] = (ts.dt.to_period("W").dt.start_time).dt.normalize()
    m["month"] = ts.dt.month
    m["weekday"] = ts.dt.day_name()
    m["product_category_name_english"] = m["product_category_name_english"].fillna("unknown")
    return m


# --------------------------------------------------------------------------
# Analysis tables
# --------------------------------------------------------------------------
def weekly_category_panel(master):
    """Category x week: units sold (rows) and average price. Input to elasticity."""
    g = master.groupby(["product_category_name_english", "week_start"])
    panel = g.agg(
        units=("order_item_id", "size"),
        avg_price=("price", "mean"),
        revenue=("price", "sum"),
        orders=("order_id", "nunique"),
    ).reset_index()
    return panel


def price_elasticity(panel, min_weeks=30, min_units_per_week=3):
    """
    Log-log OLS per category with controls:
        ln(units) = a + b*ln(avg_price) + c*week_index + d*november + error
    b is the price elasticity. The week_index term absorbs Olist's fast overall
    growth (2017-2018) and the november dummy absorbs Black Friday, so that b is
    not just picking up "units and prices both rose over time".
    Robust (HC1) standard errors; 95% confidence interval reported.
    Observational data: results are indicative, not causal.
    """
    import statsmodels.api as sm

    rows = []
    for cat, d in panel.groupby("product_category_name_english"):
        d = d[d["units"] >= min_units_per_week].copy()
        if len(d) < min_weeks or d["avg_price"].nunique() < 5:
            continue
        d["week_index"] = (d["week_start"] - d["week_start"].min()).dt.days / 7
        d["november"] = (d["week_start"].dt.month == 11).astype(int)
        X = pd.DataFrame({
            "ln_price": np.log(d["avg_price"]),
            "week_index": d["week_index"],
            "november": d["november"],
        })
        X = sm.add_constant(X)
        y = np.log(d["units"])
        fit = sm.OLS(y, X).fit(cov_type="HC1")
        b = fit.params["ln_price"]
        lo, hi = fit.conf_int().loc["ln_price"]
        rows.append({
            "category": cat,
            "n_weeks": len(d),
            "elasticity": b,
            "ci_low": lo,
            "ci_high": hi,
            "p_value": fit.pvalues["ln_price"],
            "r_squared": fit.rsquared,
            "avg_price": d["avg_price"].mean(),
            "total_revenue": d["revenue"].sum(),
        })
    res = pd.DataFrame(rows)
    if res.empty:
        return res
    res["significant_5pct"] = res["p_value"] < 0.05
    sig = res["significant_5pct"]
    neg = sig & (res["ci_high"] < 0)
    res["demand_type"] = np.select(
        [
            ~sig & (res["elasticity"] <= 0),
            ~sig,
            neg & (res["ci_high"] < -1),
            neg & (res["ci_low"] > -1),
            neg,
        ],
        [
            "unclear (not significant)",
            "unclear (not significant)",
            "elastic",
            "inelastic",
            "unit-elastic (CI includes -1)",
        ],
        default="positive (check data)",
    )
    res["suggested_action"] = res["demand_type"].map({
        "elastic": "test price cut / promotions",
        "inelastic": "room to test price increase",
        "unit-elastic (CI includes -1)": "price changes roughly revenue-neutral: test carefully",
        "unclear (not significant)": "hold: no reliable price signal",
        "positive (check data)": "hold: positive elasticity is likely a mix/trend artifact",
    })
    return res.sort_values("total_revenue", ascending=False).reset_index(drop=True)


def rfm_table(master):
    """RFM per real customer (customer_unique_id)."""
    snap = master["order_purchase_timestamp"].max() + pd.Timedelta(days=1)
    r = master.groupby("customer_unique_id").agg(
        last_purchase=("order_purchase_timestamp", "max"),
        frequency=("order_id", "nunique"),
        monetary=("price", "sum"),
    ).reset_index()
    r["recency_days"] = (snap - r["last_purchase"]).dt.days
    # rank(method="first") avoids qcut errors from heavily tied values
    r["R"] = pd.qcut(r["recency_days"].rank(method="first"), 5, labels=[5, 4, 3, 2, 1]).astype(int)
    r["M"] = pd.qcut(r["monetary"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    # most Olist customers buy once, so quintiles on F are meaningless: use bins
    r["F"] = pd.cut(r["frequency"], [0, 1, 2, np.inf], labels=[1, 3, 5]).astype(int)

    def segment(row):
        if row.R >= 4 and row.F >= 3 and row.M >= 4:
            return "Champions"
        if row.F >= 3:
            return "Repeat buyers"
        if row.R >= 4 and row.M >= 4:
            return "New high spenders"
        if row.R >= 4:
            return "Recent one-timers"
        if row.M >= 4:
            return "At-risk high spenders"
        if row.R <= 2:
            return "Lapsed"
        return "Average"

    r["segment"] = r.apply(segment, axis=1)
    return r


def category_summary(master):
    g = master.groupby("product_category_name_english")
    s = g.agg(
        units=("order_item_id", "size"),
        revenue=("price", "sum"),
        avg_price=("price", "mean"),
        median_price=("price", "median"),
        price_std=("price", "std"),
        avg_freight_ratio=("freight_ratio", "mean"),
        avg_review=("review_score", "mean") if "review_score" in master else ("price", "size"),
    ).reset_index()
    s["revenue_share"] = s["revenue"] / s["revenue"].sum()
    return s.sort_values("revenue", ascending=False)


def state_summary(master):
    return master.groupby("customer_state").agg(
        orders=("order_id", "nunique"),
        revenue=("price", "sum"),
        avg_price=("price", "mean"),
        avg_freight=("freight_value", "mean"),
        avg_delivery_days=("delivery_days", "mean"),
    ).reset_index().sort_values("revenue", ascending=False)


# --------------------------------------------------------------------------
def run(raw_dir=RAW, out_dir=OUT):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = []

    def save(df, name):
        df.to_csv(out_dir / name, index=False)
        log.append((name, len(df)))
        print(f"[saved] {name}: {len(df):,} rows")

    customers = load("customers", raw_dir)
    orders = load("orders", raw_dir)
    items = load("items", raw_dir)
    products = load("products", raw_dir)
    translation = load("translation", raw_dir)
    payments = load("payments", raw_dir)
    reviews = load("reviews", raw_dir)

    if customers is not None:
        before = len(customers)
        customers = clean_customers(customers)
        print(f"customers: {before:,} -> {len(customers):,}")
        save(customers, "customers_clean.csv")
    if orders is not None:
        before = len(orders)
        orders = clean_orders(orders)
        print(f"orders: {before:,} -> {len(orders):,}")
        save(orders, "orders_clean.csv")
    if items is not None:
        before = len(items)
        items = clean_items(items)
        print(f"order_items: {before:,} -> {len(items):,}")
        save(items, "order_items_clean.csv")
    if products is not None:
        before = len(products)
        products = clean_products(products, translation)
        print(f"products: {before:,} -> {len(products):,}")
        save(products, "products_clean.csv")
    if payments is not None:
        payments = clean_payments(payments)
        save(payments, "payments_clean.csv")
    if reviews is not None:
        reviews = clean_reviews(reviews)
        save(reviews, "reviews_clean.csv")

    needed = [customers, orders, items, products]
    if any(x is None for x in needed):
        print("\nCustomers cleaned. Add the remaining raw files to data/raw/ "
              "and re-run to build the master table and analysis tables.")
        return log

    master = build_master(items, orders, customers, products, reviews)
    save(master, "master_order_items.csv")

    panel = weekly_category_panel(master)
    save(panel, "weekly_category_panel.csv")
    save(price_elasticity(panel), "price_elasticity_by_category.csv")
    save(rfm_table(master), "rfm_customers.csv")
    save(category_summary(master), "category_summary.csv")
    save(state_summary(master), "state_summary.csv")
    return log


if __name__ == "__main__":
    run()
    sys.exit(0)