[README.md](https://github.com/user-attachments/files/36330046/README.md)
# 📦 StockSense AI 3.0

**Demand Forecasting & Inventory Planning — Machine Learning Portfolio**

StockSense AI trains a scikit-learn Random Forest on daily unit sales, evaluates it with rolling-origin backtests and two naive baselines, then produces an **illustrative** inventory policy with supplier lead time, safety stock, reorder point, and order-up-to quantity.

## Features

- Upload a CSV or use an included **synthetic** 365-day dataset for three outdoor products.
- Validate input (`date`, `product`, `units_sold`) with one consecutive daily observation per product, at least 120 days each.
- Train a Random Forest using lagged sales, rolling features, and calendar features.
- Evaluate up to three separate 28-day rolling-origin holdouts; compare Random Forest with 7-day average and weekly repeating demand.
- Show MAE, WAPE, feature importances, future forecasts and CSV export.
- Specify `on_hand`, `on_order`, `backorders`, supplier expected lead time, review coverage days, desired cycle service level, and assumed lead-time standard deviation.
- Compute forecast-informed safety stock, reorder point and suggested order quantity using a **simplified inventory model**. Export inventory report JSON.
- No LLM API key, paid services, or cloud database required.

## Run locally

```bash
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

### Automated tests

```bash
python -m unittest discover -s tests -v
```

## Deploy to Streamlit Community Cloud

Repository: `alankusumalan/stocksense-ai` (or your own repo). Set **Main file** to `streamlit_app.py`. No Secrets are required for v3.0.

## File structure

```text
stocksense-ai/
├── streamlit_app.py                  # UI and charts
├── forecast_engine.py                # ML and chronological backtesting
├── inventory_engine.py               # Stock policy calculations (NEW)
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/config.toml
├── sample_data/sales_history.csv     # Synthetic daily sales, 3 products
└── tests/
    ├── test_forecast_engine.py
    └── test_inventory_engine.py      # NEW
```

## Inventory logic

For expected supplier lead time **L** and extra coverage **R** (days):

1. Forecast daily demand over `L + R` using Random Forest trained on observed history only.
2. Estimate daily forecast error standard deviation `σe` from rolling-backtest residuals `actual − predicted`.
3. Approximate safety stock during lead time: `ceil(z × sqrt(L × σe² + (mean_daily_demand × lead_time_sd)²))`.
4. Set reorder point: `ceil(predicted_demand_during_lead_time + safety_stock)`.
5. Inventory position: `on_hand + on_order − backorders`.
6. Compute an order-up-to level using forecast demand during `L + R` plus a similar safety buffer for the longer window.
7. If inventory position is **at or below** the reorder point, suggest `max(0, order_up_to − inventory_position)` units. Otherwise suggest zero.

A cycle service level of 90%, 95%, 98%, or 99% determines `z` from the standard normal distribution. This is an **assumption-based illustration**, not a calibrated guarantee or optimal purchasing policy. The model assumes independently distributed forecast errors and independence from supplier lead time. `lead_time_sd` is an estimated **input**; no supplier history is included. Historic sales can underestimate unconstrained demand during stockouts. Purchase orders are included in inventory position without their arrival dates, so the tool cannot accurately predict stockouts before inbound deliveries. The app never places an order.

**Model selection note:** even if a baseline wins the backtest, the inventory calculation currently uses the Random Forest forecast and warns the user. This behavior is transparent by design, not silent automatic model selection.

## Demo input

- Product: `Botol Minum Outdoor`
- Supplier lead time: `7` days
- Additional coverage: `7` days
- Desired service level: `95%`
- On-hand inventory: `80` units
- Already ordered: `0` units
- Backorders: `0` units
- Supplier lead-time SD: `1.0` day (assumed)

The sample history ends **2026-11-30**. Resulting dates are an offline demo forecast from **2026-12-01**, not forecasts from the user's current date.

## Technical and portfolio learning objectives

- Time series feature engineering without future leakage.
- Chronological rolling backtesting versus baselines.
- Modeling forecast error uncertainty for safety buffers.
- Separating core logic from UI, using deterministic functions and unit tests.
- Documenting limits clearly when using predictions for inventory decisions.

**Disclaimer:** Demonstration code, synthetic data, no automatic purchasing, no supplier integration. Validate any real deployment with domain experts and actual inventory/lead-time data.
