"""Smoke test: builds tiny fake Olist tables (same schema) and runs the pipeline.
Run:  python tests/test_pipeline.py
"""
import sys, tempfile
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pipeline as p

rng = np.random.default_rng(0)


def fake_tables(n_orders=20000):
    cats = ["cama_mesa_banho", "beleza_saude", "esporte_lazer", "informatica_acessorios"]
    prods = pd.DataFrame({
        "product_id": [f"p{i}" for i in range(200)],
        "product_category_name": rng.choice(cats + [None], 200),
        "product_name_lenght": 40, "product_description_lenght": 300,
        "product_photos_qty": 2, "product_weight_g": rng.integers(0, 3000, 200),
        "product_length_cm": 20, "product_height_cm": 10, "product_width_cm": 15,
    })
    tr = pd.DataFrame({"product_category_name": cats,
                       "product_category_name_english": ["bed_bath_table", "health_beauty",
                                                         "sports_leisure", "computers_accessories"]})
    cust = pd.DataFrame({
        "customer_id": [f"c{i}" for i in range(n_orders)],
        "customer_unique_id": [f"u{i}" for i in rng.integers(0, n_orders * 9 // 10, n_orders)],
        "customer_zip_code_prefix": rng.integers(1000, 99999, n_orders),
        "customer_city": rng.choice(["sao paulo", " Rio De Janeiro"], n_orders),
        "customer_state": rng.choice(["sp", "RJ", "MG"], n_orders),
    })
    start = pd.Timestamp("2017-01-01")
    purchase = start + pd.to_timedelta(rng.integers(0, 600, n_orders), unit="D")
    orders = pd.DataFrame({
        "order_id": [f"o{i}" for i in range(n_orders)],
        "customer_id": cust["customer_id"],
        "order_status": rng.choice(["delivered", "canceled"], n_orders, p=[.95, .05]),
        "order_purchase_timestamp": purchase.astype(str),
        "order_approved_at": purchase.astype(str),
        "order_delivered_carrier_date": purchase.astype(str),
        "order_delivered_customer_date": (purchase + pd.Timedelta(days=9)).astype(str),
        "order_estimated_delivery_date": (purchase + pd.Timedelta(days=12)).astype(str),
    })
    items = pd.DataFrame({
        "order_id": orders["order_id"], "order_item_id": 1,
        "product_id": rng.choice(prods["product_id"], n_orders),
        "seller_id": "s1", "shipping_limit_date": purchase.astype(str),
        "price": np.round(rng.lognormal(4, .6, n_orders), 2),
        "freight_value": np.round(rng.uniform(0, 30, n_orders), 2),
    })
    items.loc[5, "price"] = 0  # bad row
    reviews = pd.DataFrame({
        "review_id": [f"r{i}" for i in range(n_orders)], "order_id": orders["order_id"],
        "review_score": rng.integers(1, 6, n_orders),
        "review_creation_date": purchase.astype(str),
    })
    pay = pd.DataFrame({"order_id": orders["order_id"], "payment_sequential": 1,
                        "payment_type": "credit_card", "payment_installments": 1,
                        "payment_value": items["price"] + items["freight_value"]})
    return dict(customers=cust, orders=orders, items=items, products=prods,
                translation=tr, payments=pay, reviews=reviews)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        raw, out = Path(d) / "raw", Path(d) / "out"
        raw.mkdir()
        for k, df in fake_tables().items():
            df.to_csv(raw / p.FILES[k], index=False)
        p.run(raw, out)
        for f in ["master_order_items.csv", "price_elasticity_by_category.csv",
                  "rfm_customers.csv", "category_summary.csv", "state_summary.csv"]:
            assert (out / f).exists(), f
        m = pd.read_csv(out / "master_order_items.csv")
        assert (m["price"] > 0).all()
        assert m["order_status"].eq("delivered").all()
        assert m["customer_state"].isin(["SP", "RJ", "MG"]).all()
        rfm = pd.read_csv(out / "rfm_customers.csv")
        print(rfm["segment"].value_counts().to_dict())
        print(pd.read_csv(out / "price_elasticity_by_category.csv").head(3).iloc[:, :6])
        print("ALL TESTS PASSED")
