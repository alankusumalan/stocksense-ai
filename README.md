[README.md](https://github.com/user-attachments/files/36360433/README.md)
# 📦 StockSense AI 4.0 — Multi-Product Inventory Dashboard

**Machine Learning Demand Forecasting • Inventory Policy • SQLite Demo History**

StockSense AI predicts daily sales with a Random Forest model, evaluates its accuracy against two baseline methods over chronological rolling holdouts, and simulates safety stock, reorder point, and order quantity. Version 4.0 adds a **multi-product dashboard** and **local SQLite snapshots for synthetic demo products**.

> ⚠️ Educational project. Demo data is synthetic, no real purchase orders are placed, and the forecasts do not automatically update to today's date. Local SQLite storage on Streamlit Community Cloud is **ephemeral** and may be lost on restart or redeployment. Snapshots are **shared across visitors** if hosted publicly. Do not use real inventory records or private information in the shared database.

## Features

### 📈 Analisis Produk

- Use bundled synthetic CSV or upload a structured CSV with `date,product,units_sold`.
- Validate daily date continuity and numeric nonnegative unit sales (min. 120 observations per product).
- Train Random Forest with lag and rolling features.
- Run up to three 28-day rolling backtests and compare to 7-day average and weekly-repeat baselines.
- Display MAE, WAPE, feature importances and future predictions; download CSV results.
- Plan inventory with lead time, safety stock, reorder point, on-hand, on-order and backorders.
- Save **demo-only** forecast+inventory snapshots into SQLite; raw sales data is not saved.

### 📊 Inventory Dashboard

- List the most recently **saved** inventory simulation per product.
- View total proposed replenishment units, number of products needing restock, and per-product details.
- For the three included synthetic products, run a batch calculation with explicitly labeled fictional starting stocks.
- Export the overview as CSV.

### 🗄️ Riwayat SQLite

- View the newest 500 saved synthetic demo snapshots.
- Export historical overview CSV or JSON snapshots.
- Stored values include forecast evaluation metrics and inventory plans—not individual sales observations.

## Files

```text
stocksense-ai/
├── streamlit_app.py              # 3-page Streamlit interface
├── forecast_engine.py            # Random Forest & rolling backtests (unchanged from v3)
├── inventory_engine.py           # Inventory policy math (unchanged from v3)
├── db_engine.py                  # NEW SQLite demo snapshots & summary
├── requirements.txt
├── README.md
├── .gitignore                    # UPDATED: prevents committing runtime databases
├── .streamlit/config.toml
├── sample_data/sales_history.csv # Synthetic daily sales data
└── tests/
    ├── test_forecast_engine.py
    ├── test_inventory_engine.py
    └── test_db_engine.py         # NEW database tests
```

Runtime-only folder created when the app starts: `runtime/` (SQLite file, ignored by Git).

## How to run

```bash
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

Run automated tests:

```bash
python -m unittest discover -s tests -v
```

No API key or paid LLM service is needed. The app relies on Python, Pandas and scikit-learn.

## Upgrade from StockSense AI 3.0

Replace whole file contents in your existing GitHub repository:

1. `streamlit_app.py`
2. `README.md`
3. `.gitignore`

Create new files:

4. `db_engine.py`
5. `tests/test_db_engine.py`

**Do not change** `forecast_engine.py`, `inventory_engine.py`, `requirements.txt`, `.streamlit/config.toml`, the CSV, or existing tests. The *complete* ZIP includes every file if you prefer a full clean repository.

## Demo walkthrough

1. Open the **📊 Inventory Dashboard** page. Select **Data demo**.
2. Open **Isi dashboard dengan analisis seluruh produk demo**.
3. Click **Analisis & simpan semua produk demo**. This calculates the three products using the existing forecasting pipeline, then stores the resulting demo snapshots.
4. Confirm the table, KPI cards and product chart display; optionally download CSV.
5. Open **🗄️ Riwayat SQLite**. Confirm snapshots appear and export JSON.
6. Open **📈 Analisis Produk**, choose one demo product, adjust supplier lead time, stock, and service level; click **Analisis Prediksi & Keputusan Stok** then **Simpan Analisis Data Demo ke SQLite**.
7. Return to the dashboard to see the newest saved result for this product.

**Demo batch inputs:** lead time 7 days, coverage 7 days, service level 95%, standard deviation of supplier lead time assumed 1 day; on-hand 80 units for Botol Minum Outdoor, 40 for Tas Daypack 20L, and 60 for Jaket Hujan.

**Dates:** The bundled sample sales history ends on **November 30, 2026**, so forecasts begin December 1, 2026. They are not predictions for the user's current date.

## Limitations and security

- **No durable database on Community Cloud:** local writes may be removed on app restart/redeploy. Export CSV or JSON backups; use an external managed SQL database for production persistence.
- **Demo snapshots are shared:** any visitor using the same running app instance can see saved demo records. Do not store personal or business-sensitive information. Saving is intentionally disabled for uploaded CSV datasets.
- **No individual logins:** a public shared demo is not multi-tenant storage. Real business use requires authenticated accounts and tenant-level access control.
- **SQLite persistence is different from production:** a local run retains the DB file across Streamlit reruns, but deploying the app on Community Cloud does not promise durable storage.
- **No automatic ordering:** a reorder recommendation is an illustration, not a purchase order or guarantee of stock availability.
- **No supplier arrivals modeled:** `on_order` includes outstanding purchase quantities without estimated arrival times.
- **Historical stockouts:** sales may understate demand when past inventory was unavailable.
- **Method selection:** reorder planning uses Random Forest results even when a baseline wins backtesting; this is explicitly disclosed in the app.
- **Forecast uncertainty:** uses an illustrative approximation; normality and independence assumptions may fail in actual retail datasets.

## Technical highlights for portfolio

- Separate machine learning, inventory maths and SQL persistence layers.
- Deterministic time-series evaluation and anti-leakage checks.
- SQLite table schema and parameterized SQL statements.
- Data fingerprint filtering to avoid mixing demo histories with different CSV versions.
- Unit testing with isolated temporary SQLite databases; no API keys needed.

Future stage: production data architecture (persistent managed PostgreSQL, migrations, auth/RBAC, async jobs, monitoring and CI/CD).
