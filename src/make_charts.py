"""
Builds the README charts from data/processed/ and saves PNGs to images/.
Run from the project root:  python src/make_charts.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
IMG = ROOT / "images"
IMG.mkdir(exist_ok=True)

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 10})
BLUE, GREY = "#2563eb", "#9ca3af"


def save(name):
    plt.tight_layout()
    plt.savefig(IMG / name)
    plt.close()
    print("saved", name)


master = pd.read_csv(DATA / "master_order_items.csv")
cat = pd.read_csv(DATA / "category_summary.csv")
state = pd.read_csv(DATA / "state_summary.csv")
rfm = pd.read_csv(DATA / "rfm_customers.csv")
el = pd.read_csv(DATA / "price_elasticity_by_category.csv")

# 1. Monthly revenue
m = master.groupby("year_month")["price"].sum()
m = m[m.index >= "2017-01"]          # earliest months are tiny
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(m.index, m.values, color=BLUE, marker="o")
ax.set_title("Monthly revenue (item price)")
ax.set_ylabel("Revenue (BRL)")
ax.set_xticks(range(0, len(m), 3))
ax.set_xticklabels(m.index[::3], rotation=45)
save("01_monthly_revenue.png")

# 2. Top 10 categories by revenue share
t = cat.nlargest(10, "revenue").iloc[::-1]
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(t["product_category_name_english"], t["revenue_share"] * 100, color=BLUE)
ax.set_title("Top 10 categories by share of revenue")
ax.set_xlabel("% of total revenue")
save("02_top_categories.png")

# 3. Elasticity with confidence intervals (significant categories only)
s = el[el["significant_5pct"]].sort_values("elasticity")
colors = [BLUE if d in ("inelastic", "elastic", "unit-elastic (CI includes -1)")
          else GREY for d in s["demand_type"]]
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.errorbar(s["elasticity"], range(len(s)),
            xerr=[s["elasticity"] - s["ci_low"], s["ci_high"] - s["elasticity"]],
            fmt="none", ecolor="black", capsize=3, zorder=1)
ax.scatter(s["elasticity"], range(len(s)), c=colors, s=60, zorder=2)
ax.axvline(0, color="black", lw=0.8)
ax.axvline(-1, color="red", lw=0.8, ls="--")
ax.set_yticks(range(len(s)))
ax.set_yticklabels(s["category"])
ax.set_title("Price elasticity with 95% CI (significant categories only)\n"
             "blue = economically sensible, grey = positive (likely mix effect)")
ax.set_xlabel("Elasticity (red dashed line = -1)")
save("03_elasticity_ci.png")

# 4. Average freight by state
f = state.nlargest(15, "avg_freight").iloc[::-1]
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(f["customer_state"], f["avg_freight"], color=BLUE)
ax.set_title("15 states with the highest average freight per item")
ax.set_xlabel("Average freight (BRL)")
save("04_freight_by_state.png")

# 5. RFM segment sizes
r = rfm["segment"].value_counts().iloc[::-1]
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.barh(r.index, r.values, color=BLUE)
ax.set_title(f"Customer segments (one-time buyers: {(rfm.frequency == 1).mean():.0%})")
ax.set_xlabel("Customers")
save("05_rfm_segments.png")

# 6. Review score by price band
mm = master.dropna(subset=["review_score"]).copy()
mm["price_band"] = pd.qcut(mm["price"], 5, labels=["Lowest 20%", "Low", "Mid", "High", "Highest 20%"])
b = mm.groupby("price_band", observed=True)["review_score"].mean()
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(b.index.astype(str), b.values, color=BLUE)
ax.set_ylim(3.5, 4.6)
ax.set_title("Average review score by price band")
ax.set_ylabel("Mean review score (1-5)")
save("06_review_by_price_band.png")