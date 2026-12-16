[MODEL_CARD.md](https://github.com/user-attachments/files/36440399/MODEL_CARD.md)
# StockSense AI 6.0 — Model Card

## Intended use

A teaching/portfolio project for **offline daily unit-sales forecasting** and **illustrative inventory planning**. Not intended for automatic purchasing or financial/operational decision-making without business validation.

## Inputs

A daily CSV with exactly the required columns: `date`, `product`, `units_sold`. At least 120 consecutive calendar days per product. Sales must be nonnegative integers. The included dataset is **synthetic** and contains 365 days of observations for three example outdoor products, ending on **2026-11-30**.

## Model

Random Forest Regressor (`scikit-learn`) with deterministic seed 42. Features use prior observed/predicted values only: lags 1/7/14, rolling means 7/14, rolling standard deviation 7, calendar day/week/month, and weekend flag. A recursive multi-day forecast rolls previously predicted sales into subsequent lag features.

## Backtesting design

Up to three nonoverlapping 28-day rolling-origin chronological test folds. Each fold trains using dates **strictly before** the fold and predicts all 28 days recursively. The full model is refitted after evaluation to generate a future forecast. Avoid random train/test shuffling for chronological sales series.

## Baselines

1. Mean observed sales from the seven days immediately before the test fold (constant forecast for the test window).
2. Weekly-repeat forecast based on those seven prior observations.

The baseline is **not** replaced automatically in the inventory planner: StockSense's safety stock remains based on Random Forest forecast residuals. This is disclosed in the app and is a decision risk to review.

## Metrics

- **MAE (units/day)** = mean absolute forecast error.
- **WAPE (%)** = 100 × sum absolute error / sum actual sales over held-out points. Undefined if all actual sales are zero.
- Report model vs both baselines per product. Comparing MAE magnitudes across products of different sales volumes can be misleading.

The outputs are *offline backtesting results*, not measured real-world deployment performance.

## Monitoring prototype (Version 5.0)

- **Data freshness**: days since last historical observation, measured against today's date.
- **Model relative to baseline**: flag if Random Forest MAE is higher than the better baseline.
- **WAPE alert**: default threshold 30%; configurable in the UI.
- **Recent-demand-change indicator**: compare mean sales of the most recent 28 days with the preceding 28, default alert threshold ±35%. This is **not** a statistical model drift detector; seasonality and promotions can explain a change.

Alert thresholds are illustrative, **not industry-standard acceptance thresholds**. A warning is a cue for review, not evidence of a failed production model. Evaluations do not continuously observe real sales, and there is no inference logging or online retraining.

## Inventory policy assumptions

Calculates approximate safety stock and reorder point using estimated daily backtest residual variance, assumed supplier lead-time variability, and normal quantiles at selected cycle service levels. The formula assumes independent daily errors and approximate normality. It does not model stockouts, lost sales, censored demand, supplier variability by season, capacity or order constraints, and it does not guarantee a fill rate.

## Data access and privacy

Uploaded CSVs are processed in the user's current Streamlit session, not written into the shared SQLite demo database. SQLite snapshots are **synthetic-demo-only** and accessible across users of the public Streamlit app. On Streamlit Community Cloud, local SQLite is not durable across restarts/redeployments. No Groq key or external model API is used.

## Validation and reproducibility

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m scripts.evaluate_demo --output artifacts/evaluation_report.json
```

The GitHub Actions workflow runs these checks on pushes and pull requests to `main` and uploads evaluation JSON and CSV as artifacts. See README for how to find them.

## Next engineering steps

Persist to authenticated external DB, implement scheduled checks from continuously updated data, calibrate probabilistic uncertainty, evaluate per-SKU performance and seasonal subgroup errors, compare seasonal baselines, add automated model-regression thresholds based on a held-out acceptance suite, and isolate per-user data.

---

## Version 6.0 addendum — experiments and inventory scenarios

**Experiment Lab:** Candidate methods (Random Forest, 7-day mean, last-week repeat) are compared on identical chronological fold rows from the existing `evaluate_and_forecast` procedure. Rankings use aggregate MAE; RMSE, WAPE and signed bias are also displayed. Ties are broken deterministically in method declaration order. A retrospective benchmark winner is *not* guaranteed to outperform on future periods. No hyperparameter search is conducted, and no final, previously unseen holdout set is provided. The Experiment Lab stores only approved synthetic-demo metrics in a separate SQLite table; data uploaded by an app visitor is not written there.

**Scenario Simulator:** The four service-level rows use the same Random Forest forecast and same rolling-origin residuals; only the target cycle service level varies. Purchase capital is order quantity multiplied by an input hypothetical unit price. The inventory holding-cost *proxy* multiplies target safety stock by a hypothetical per-unit monthly storage rate; it is not measured cost or an optimization objective. A budget flag simply checks `purchase_capital <= entered_budget` and does not prove service feasibility. Supplier availability, minimum order quantity, shipping, real shortage penalties, and the timing of existing purchase orders are not modeled.

**Reproducibility:** `python -m scripts.evaluate_demo` includes method comparisons in its JSON output and writes a third CSV for experiment rankings. GitHub Actions checks all unit tests and attaches reports on each supported trigger. This remains an offline educational demonstration, not automatic model retraining or live production monitoring.
