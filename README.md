[README.md](https://github.com/user-attachments/files/36440373/README.md)
# 📦 StockSense AI 6.0 — Demand Forecasting, Experiment Tracking & Scenario Simulation

**Python • Pandas • scikit-learn • Streamlit • SQLite • GitHub Actions**

StockSense AI is an end-to-end Machine Learning portfolio demo. It validates daily sales, trains a Random Forest model with leak-resistant lag/rolling features, backtests it against simple baselines, simulates inventory reorder policies, and records **synthetic-only experiment results**. No LLM API key or external paid service is required.

> **Portfolio/simulation only.** The included sales history, prices, and stock positions are synthetic. The project is not a live inventory system. **No buying is automated**, and simulated service-level targets are not guarantees of real-world stock availability.

## App pages

| Page | Purpose |
|---|---|
| 📈 Analisis Produk | Forecast sales, review rolling backtests and feature importance, calculate inventory order simulations. |
| 📊 Inventory Dashboard | Compare latest synthetic snapshots for three products; export CSV. |
| 🗄️ Riwayat SQLite | View/export locally stored **demo-only** inventory snapshots. |
| 🧪 Model Monitoring | Run offline evaluation of data freshness, model MAE against baseline, WAPE, and recent sales changes. |
| 🔬 Experiment Lab — NEW | Compare three candidate methods on the **same backtest rows**, rank by MAE, inspect fold metrics, and optionally save synthetic-demo metrics to SQLite. |
| 💸 Scenario Simulator — NEW | Compare safety stock, reorder points, order quantities, and assumed purchase capital across 90%, 95%, 98%, and 99% target service levels. |

## What's new in 6.0

- `experiment_engine.py`: rank Random Forest, seven-day average, and weekly-repeat using the same chronological validation rows. Provides MAE, RMSE, WAPE and signed bias. Winner is the lowest-MAE method on historical folds, **not a guarantee of future accuracy**.
- `scenario_engine.py`: call the validated inventory policy four times with varying target cycle service levels. Uses **user-entered illustrative purchase/holding-cost assumptions** and checks a hypothetical spending limit.
- **Demo-only experiment log** stored in the existing SQLite file, as a separate table. Uploaded CSVs and actual customer records **must not be stored** in this shared database.
- 75 unit tests, including input validation, benchmark selection, database guardrails, and scenario-cost calculations.
- Offline GitHub Actions evaluation now produces a JSON report, monitoring CSV, and **experiment comparison CSV**.
- No changes to `requirements.txt`, `forecast_engine.py`, `inventory_engine.py`, or the sample CSV.

## Repository structure

```text
stocksense-ai/
├── .github/workflows/ci.yml
├── .streamlit/config.toml
├── sample_data/sales_history.csv
├── scripts/
│   ├── __init__.py
│   └── evaluate_demo.py
├── tests/
│   ├── test_forecast_engine.py
│   ├── test_inventory_engine.py
│   ├── test_db_engine.py
│   ├── test_monitoring_engine.py
│   ├── test_experiment_engine.py      # NEW
│   └── test_scenario_engine.py        # NEW
├── forecast_engine.py
├── inventory_engine.py
├── db_engine.py
├── monitoring_engine.py
├── experiment_engine.py              # NEW
├── scenario_engine.py                # NEW
├── streamlit_app.py                  # UPDATED
├── MODEL_CARD.md                     # UPDATED
├── UPGRADE_GUIDE.txt                 # UPDATED
├── requirements.txt
├── .gitignore
└── README.md
```

## Run locally

Requires Python 3.11+ and installed packages listed in `requirements.txt`.

```bash
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Run all tests and offline reports

```bash
python -m unittest discover -s tests -v
python -m scripts.evaluate_demo --output artifacts/evaluation_report.json
```

This produces:

- `artifacts/evaluation_report.json` — monitoring + model comparisons
- `artifacts/evaluation_report.csv` — monitoring table
- `artifacts/evaluation_report_experiments.csv` — three methods per product, sorted by MAE

GitHub Actions runs the same checks on pushes/PRs to `main`, and uploads these generated files as an artifact named `stocksense-v60-offline-evaluation`.

## Example test — sample products (offline demo)

| Product | RF MAE | Avg-7 MAE | Weekly-repeat MAE | Winner by MAE |
|---|---:|---:|---:|---|
| Botol Minum Outdoor | 3.84 | 4.51 | **3.81** | Pola minggu lalu |
| Jaket Hujan | **2.92** | 3.47 | 3.05 | Random Forest |
| Tas Daypack 20L | **3.11** | 4.09 | 4.55 | Random Forest |

All metrics are from **three chronological 28-day backtest folds** on synthetic daily sales ending **2026-11-30**. They are not real-world forecast accuracy. Minor differences are possible with dependency versions.

## Experiment Lab quick test

1. Open **🔬 Experiment Lab**.
2. Select **Botol Minum Outdoor**, click **Jalankan Benchmark**.
3. Confirm a ranking of three methods, MAE/RMSE/WAPE, fold breakdown, and CSV/JSON download.
4. If using **Data demo**, click **Simpan eksperimen Data demo ke SQLite**. It adds an entry to the shared demo-only experiment log.
5. For uploaded CSV, benchmark results remain session-only; no experiment is saved to shared SQLite.

## Scenario Simulator quick test

1. Open **💸 Scenario Simulator**.
2. Select **Botol Minum Outdoor**, lead time = 7 days, review coverage = 7 days, 80 on-hand units, 0 inbound/backorders.
3. Set assumed purchase cost to Rp100,000/unit and holding-cost proxy to Rp1,000/unit/month; set a hypothetical order budget.
4. Click **Bandingkan Empat Skenario**. Review 90/95/98/99% rows and download the CSV/JSON.
5. Changing assumptions changes simulated order quantities and budget flags; **no purchases are made**.

**Cost caveat:** purchase capital = proposed order quantity × entered unit price. Monthly holding-cost *proxy* = target safety stock × assumed monthly cost per unit. It is **not** realized holding cost, an optimized purchasing strategy, total operating cost, or a calibrated probability of lost sales. Inventory decisions remain subject to human review.

## Dataset, privacy and persistence

- Bundled CSV is synthetic: 365 daily rows per each of three demo products.
- Uploaded CSV must have `date,product,units_sold`, be consecutive daily observations for each product, and meet minimum history length requirements.
- CSV uploads are processed in memory. Raw uploaded sales are **not persisted** in the SQLite demo database.
- SQLite log uses a **shared local file** in `runtime/`, visible to app visitors and **not durable** on Streamlit Community Cloud restarts/redeploys. Do not store business-sensitive records in the public demo.
- Use an authenticated external database for real production deployments.

## Model and engineering limitations

- Recursive horizon forecasts can accumulate uncertainty and forecast bias.
- Model comparisons use historical folds, not a separate untouched final test set or post-deployment actuals.
- Feature importance is not a causal explanation.
- Safety stock assumes approximations about normality, stable error distributions, and variable supplier lead time.
- Higher service-level targets generally increase safety buffers and proposed capital, but do **not** guarantee service levels will be reached.
- Monitoring is offline and does not yet observe live realized outcomes.

See [MODEL_CARD.md](MODEL_CARD.md) for details.

## Resume-ready project description (adapt to your own work)

> Built StockSense AI, a modular demand-forecasting and inventory-simulation application in Python and Streamlit. Implemented chronological rolling-origin evaluation, baseline benchmarking, synthetic-demo experiment logging with SQLite, cost-scenario comparison, unit testing, and CI artifacts using GitHub Actions. Documented limitations for forecasts, safety stocks and nonpersistent deployment storage.
