[README.md](https://github.com/user-attachments/files/36229160/README.md)
# 📦 StockSense AI — Demand Forecasting & Inventory Planning

**StockSense AI v0.2** is a portfolio project demonstrating **real machine learning**, not a generic LLM chatbot. It trains a scikit-learn Random Forest regressor to predict daily unit sales and demonstrates simple restock planning.

> **Demo only:** The included sales history is synthetic; any restock quantity is illustrative and not a production purchase-order recommendation.

## Features

- Demo CSV with three fictional retail products and 365 days per product.
- Upload your own daily CSV data (`date,product,units_sold`).
- Data-quality checks: nonnegative integer quantities, duplicates, missing days, at least 120 observations per product.
- Lag and rolling-window feature engineering using **past data only**.
- Random Forest regression and **rolling-origin recursive backtests** over up to three disjoint 28-day periods.
- Compare Random Forest to 7-day mean and weekly seasonal naive baselines with MAE/WAPE.
- Recursive forecasts for 1–30 days, visualization and CSV export.
- Simple restock estimator based on forecast demand, manually entered stock and buffer.
- No API key or paid service required.

## Technology

Python • Streamlit • Pandas • NumPy • scikit-learn • unittest

## Files

```text
stocksense-ai/
├── streamlit_app.py           # Streamlit user interface
├── forecast_engine.py         # ML pipeline, validation, backtest, forecast
├── requirements.txt           # Python dependencies
├── sample_data/
│   └── sales_history.csv      # SYNTHETIC sample sales data
├── tests/
│   └── test_forecast_engine.py # Unit + end-to-end tests
├── .streamlit/
│   └── config.toml            # App theme
├── .gitignore
└── README.md
```

## Run locally

```bash
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Run tests

```bash
python -m unittest discover -s tests -v
```

## Deploy

1. Create a GitHub repository named `stocksense-ai`.
2. Upload the **contents** of this project to the repository root.
3. Create a new app at [Streamlit Community Cloud](https://share.streamlit.io/).
4. Select the repository, `main` branch, and main file `streamlit_app.py`.
5. Deploy. **No Groq key / other API key is required for v0.1.**

## Expected CSV data format

```csv
date,product,units_sold
2026-11-28,Botol Minum Outdoor,20
2026-11-29,Botol Minum Outdoor,25
```

Provide **at least 120 consecutive daily observations per product**, one row per calendar date and product. A zero means **verified zero sales**, not an unreported date. Avoid uploading sensitive internal company data to a public demo.

## What's new in v0.2

- Up to 3 rolling-origin folds (28 days each), with earlier-only training data.
- Two meaningful baselines: average of recent 7 days and weekly seasonal naive.
- Per-fold MAE table, combined backtest chart, and CSV export.
- Feature importance for explaining model inputs (not causality).
- With only 120 days of data, the app uses one fold, not three.

## Methodology and safeguards

1. Sort by date and validate all rows.
2. Build past-only predictors: lag-1, lag-7, lag-14, rolling means/stdev, weekday, month.
3. Use up to three 28-day non-overlapping test periods and train before each test block.
4. Forecast each 28-day block **recursively** using predictions as lagged values; never feed the holdout actuals into that fold.
5. Compute MAE and WAPE and compare Random Forest with both recent-average and weekly-pattern baselines.
6. Refit on all historical sales and recursively forecast the next 1–30 days.
7. Illustrative restock quantity = `max(0, ceil(sum(forecast) + buffer - current_stock))`.

**Limitations:** This is a single 28-day backtest, not repeated walk-forward validation. A tree model cannot reliably extrapolate unseen trends. No external holidays, promotions, supplier lead-time uncertainty, inbound orders, stockouts, capacity constraints, price effects, or model confidence intervals are modeled. Last date in the CSV determines the forecast start (the demo data ends 2026-11-30). Neither performance nor purchasing outcomes are guaranteed.

## Portfolio progression

- **v0.1:** Validated CSV → feature engineering → ML backtest → forecast dashboard.
- **v0.2:** Rolling backtesting folds, comparative baselines and feature importance.
- **v0.3:** Better reorder point logic including stockouts, lead time and service levels.
- **v0.4:** Database-backed inventory history and dashboards.
- **v0.5:** Model monitoring, GitHub Actions, deployment documentation.
