[README.md](https://github.com/user-attachments/files/36390513/README.md)
# 📦 StockSense AI 5.0 — Demand Forecasting, Inventory Planning & ML Monitoring

**Python • Pandas • scikit-learn • Streamlit • SQLite • GitHub Actions**

StockSense AI is a portfolio project demonstrating an end-to-end tabular ML workflow: daily sales validation, feature engineering, Random Forest demand forecasts, chronological backtests against simple baselines, inventory reorder simulations, SQL-backed demo summaries, and reproducible offline model monitoring.

**Version 5.0 adds a dedicated Monitoring & Evaluation page and automatic CI checks.** It does not need an LLM API key or a paid data source.

> **Demo only:** All bundled sales and inventory figures are synthetic. StockSense AI is not connected to real-time inventory, payments, suppliers, or shopping orders. Inventory suggestions must be checked by humans.

## What the app does

| Page | Description |
|---|---|
| 📈 Analisis Produk | Train and forecast a selected product, display rolling backtests, MAE/WAPE and feature importance, calculate safety stock/reorder point/order quantity. |
| 📊 Inventory Dashboard | View saved summaries of multiple synthetic products and simulate a full batch; export dashboard CSV. |
| 🗄️ Riwayat SQLite | Review and export saved synthetic-demo snapshot history to CSV/JSON. |
| 🧪 Model Monitoring | Re-evaluate all three products, compare MAE against baselines, flag data staleness, high WAPE and recent-demand changes; export offline monitoring report. |

## What's new in Version 5.0

- **Monitoring engine** (`monitoring_engine.py`): validated checks with configurable warning thresholds.
- **Offline evaluation script** (`python -m scripts.evaluate_demo`): evaluates the included CSV, prints result summaries, writes `artifacts/evaluation_report.json` and `.csv`.
- **Continuous Integration** (`.github/workflows/ci.yml`): syntax checking, all unit tests, offline evaluation on pushes/PRs and manual dispatch. Uploads downloadable report artifacts.
- **Model Card** (`MODEL_CARD.md`): methodology, limitations and scope of each metric.
- Maintains all v4 dashboard, inventory policy and SQLite functions; uses no new Python library dependencies.

## Project structure

```text
stocksense-ai/
├── streamlit_app.py                 # Streamlit UI: 4 pages
├── forecast_engine.py               # Rolling-origin Random Forest & baselines (v4 unchanged)
├── inventory_engine.py              # Inventory policy (v4 unchanged)
├── db_engine.py                     # SQLite demo snapshots (v4 unchanged)
├── monitoring_engine.py             # NEW offline monitoring checks
├── scripts/
│   ├── __init__.py
│   └── evaluate_demo.py             # NEW CLI evaluation
├── tests/
│   ├── test_forecast_engine.py
│   ├── test_inventory_engine.py
│   ├── test_db_engine.py
│   └── test_monitoring_engine.py     # NEW monitoring tests
├── .github/workflows/ci.yml         # NEW GitHub Actions
├── sample_data/sales_history.csv    # Synthetic historical sales
├── .streamlit/config.toml
├── requirements.txt
├── .gitignore
├── MODEL_CARD.md                     # NEW evaluation documentation
└── README.md
```

## Run locally

Use Python 3.11 or newer:

```bash
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

The Streamlit demo runs entirely locally with no Groq or OpenAI key.

## How to test and evaluate

From the repository root:

```bash
python -m unittest discover -s tests -v
python -m scripts.evaluate_demo --output artifacts/evaluation_report.json
```

The evaluation writes both a JSON report and a CSV summary. The `.gitignore` excludes generated artifacts, local SQLite, environment variables and caches.

### Example results — bundled synthetic dataset, evaluated 2026-12-15

| Product | Random Forest MAE | 7-day average MAE | Weekly-repeat MAE | WAPE RF |
|---|---:|---:|---:|---:|
| Botol Minum Outdoor | 3.84 | 4.51 | **3.81** | 15.76% |
| Jaket Hujan | **2.92** | 3.47 | 3.05 | 19.72% |
| Tas Daypack 20L | **3.11** | 4.09 | 4.55 | 23.58% |

MAE is measured in **units/day** and lower values are better. Random Forest was **not** the best method on every product: weekly-repeat was slightly better for Botol Minum Outdoor. This is a deliberate part of the project: **always compare a sophisticated ML model with simple baselines**.

The data end date is **2026-11-30**. The monitoring page may flag staleness after the configured 30-day threshold; this is expected for a static demo dataset and is **not evidence of production model failure**. Offline WAPE and demand change are diagnostic metrics; they do not establish model drift.

## GitHub Actions — checking the results

1. Open your repository on GitHub and select **Actions**.
2. Select **StockSense AI CI & Offline Evaluation**.
3. Open the newest run and check the **test-and-evaluate** job (green check means the workflow succeeded).
4. From the run summary, download the **stocksense-offline-evaluation** artifact to inspect the JSON and CSV. The workflow can also be triggered manually with **Run workflow**.

No API key, passwords, or Secrets are required.

## Deployment

Deploy from the same repository on [Streamlit Community Cloud](https://share.streamlit.io/) using `streamlit_app.py` as the main file. Commit any upgrades to the branch used by Streamlit.

Local SQLite in Streamlit Community Cloud is **not durable**: the filesystem can be recreated on restart/redeployment. The sample-demo database is shared across visitors of one public app instance, so **do not store real inventory records or private data**. Uploaded CSVs are not saved into the shared demo database.

## How monitoring works

The new engine checks:

- Data age (default warning after 30 days).
- Whether Random Forest MAE is higher than the best baseline's MAE.
- Backtest WAPE (default threshold 30%).
- Change in mean sales of the last 28 days relative to the 28 days before that (default ±35%).

**Thresholds are illustrative and adjustable.** A rise in sales is not necessarily model drift; the data may reflect normal seasonality or marketing campaigns. Read the full [MODEL_CARD.md](MODEL_CARD.md) for methodology, safety limitations, and recommended next steps.

## Engineering skills demonstrated

- Python modular architecture, data validation, Pandas and scikit-learn
- Lag/rolling feature engineering with time-aware leakage prevention
- Recursive multi-step forecasting; multiple chronological backtest folds
- Baseline comparison; MAE/WAPE; basic monitoring diagnostics
- Inventory planning with explicit uncertainty assumptions
- SQLite read/write and data-export workflows
- Unit tests + GitHub Actions CI + reproducible evaluation artifacts

## Roadmap

Potential Version 6: externally hosted authenticated PostgreSQL, dataset version tracking, real product integrations with authorized data, model registry, and scheduled monitoring after ground-truth sales become available.
