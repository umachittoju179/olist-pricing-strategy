# E-commerce Pricing Strategy: Olist (Brazil)

Data cleaning, price elasticity and customer segmentation on the Olist Brazilian e-commerce dataset (~100k orders, 2016-2018) to find where pricing and retention can be improved.

## Business questions
1. Which product categories are price-elastic or inelastic?
2. Where is there room to test price increases or promotions?
3. How does freight cost vary by state?
4. Which customer segments (RFM) matter for revenue?

## Dataset
[Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (Kaggle). Download the CSVs into `data/raw/` (not committed to the repo).

## Tools
Python (pandas, statsmodels, matplotlib), Jupyter, Power BI.

## Approach
1. **Cleaning** (`src/pipeline.py`): fixed zip codes that lost leading zeros, standardised text, removed invalid prices and duplicates, parsed dates, translated category names, kept delivered orders only.
2. **Master table:** items joined to orders, customers, products and reviews (110,197 items).
3. **Price elasticity:** log-log regression of weekly units on weekly average price per category, controlling for a time trend and the November (Black Friday) spike, with robust standard errors and 95% confidence intervals.
4. **RFM segmentation** by unique customer (93,358 customers).
5. **Charts** (`src/make_charts.py`).

## Key findings
- **Revenue is spread across many categories.** The top 5 (health_beauty, watches_gifts, bed_bath_table, sports_leisure, computers_accessories) make up about 40% of item revenue; no single category exceeds about 9%.
- **97% of customers bought only once.** Only 1,865 are repeat buyers and 936 are Champions (about 3% combined).
- **Freight is highest in remote states.** Paraiba (PB) and Roraima (RR) average about 43 per item and Rondonia (RO) about 41, with delivery times of 19-28 days.
- **Price sensitivity is detectable in only 8 of 45 categories.** A naive model gave positive (wrong-sign) elasticities for over half the categories because Olist grew rapidly in 2017-2018; adding a time trend and November control removed most of this bias.
  - Inelastic: garden_tools (-0.61), consoles_games (-0.26), industry_commerce_and_business (-0.47)
  - Elastic-leaning: office_furniture (-1.37, CI includes -1)
  - Four categories had significant *positive* elasticity, most likely product-mix effects, so they are flagged rather than interpreted.

![Elasticity](images/03_elasticity_ci.png)
![Monthly revenue](images/01_monthly_revenue.png)
![Top categories](images/02_top_categories.png)
![Freight by state](images/04_freight_by_state.png)
![RFM segments](images/05_rfm_segments.png)

## Recommendations
1. **Test price increases** in garden_tools, consoles_games and industry_commerce_and_business using A/B tests on a subset of products, tracking revenue as well as units.
2. **Test a promotion** in office_furniture, treated as a hypothesis because its confidence interval includes -1.
3. **Prioritise retention.** With 97% one-time buyers, post-purchase offers for the "Recent one-timers" and "At-risk high spenders" segments may matter more than category-level price changes.
4. **Review shipping costs for remote states** (PB, RR, RO), for example through free-shipping thresholds or regional pricing tests.

## Limitations
- Olist has no discount, quantity or experiment data, so elasticity comes from weekly units vs. average price and is observational, not causal.
- 45 categories were tested at the 5% level, so a couple of "significant" results may be chance. Validate with A/B tests.
- Data covers 2016-2018 only.

## How to run
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
# put raw CSVs in data/raw/
python src/pipeline.py
python src/make_charts.py
```

## Project structure
```
data/raw/         raw Kaggle files (not committed)
data/processed/   cleaned and analysis-ready tables
src/pipeline.py   cleaning + analysis
src/make_charts.py  README charts
notebooks/        cleaning, analysis prep, visualization
docs/             data dictionary
images/           charts
dashboard/        Power BI file (coming soon)
```