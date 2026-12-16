"""Reproducible, fully offline StockSense AI 6.0 evaluation.

Usage: python -m scripts.evaluate_demo --output artifacts/evaluation_report.json
Generates monitoring JSON/CSV plus a candidate-method comparison CSV.
No external API, credentials, SQLite, or Streamlit required.
"""
from __future__ import annotations

import argparse
import json
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

from experiment_engine import compare_backtest_methods
from forecast_engine import evaluate_and_forecast, prepare_sales_data
from monitoring_engine import assess_product_monitoring, monitoring_table

BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CSV = BASE_DIR / "sample_data" / "sales_history.csv"


def evaluate_dataset(csv_path: Path, reference_date: date | None = None) -> dict:
    data = prepare_sales_data(pd.read_csv(csv_path))
    records = []
    experiments = []
    for product, group in data.groupby("product", sort=True):
        analysis = evaluate_and_forecast(group, horizon=14)
        records.append(assess_product_monitoring(
            group, analysis,
            as_of=reference_date or date.today(),
            stale_after_days=30,
            max_wape_pct=30.0,
            demand_shift_pct=35.0,
        ))
        experiments.append({
            "product": product,
            "benchmark": compare_backtest_methods(analysis),
        })
    return {
        "project": "StockSense AI",
        "version": "6.0",
        "evaluation_type": "offline rolling-origin backtest of synthetic daily sales",
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": str(csv_path.name),
        "products": records,
        "experiments": experiments,
        "limitations": [
            "Offline backtests, not live future accuracy.",
            "Synthetic data only; no proven generalization to actual stores.",
            "Candidate methods share the same folds and dates; no model hyperparameter tuning.",
            "No automated buying or calibrated stockout-risk estimate.",
            "Data freshness warnings are relative to evaluation date.",
        ],
    }


def write_report(report: dict, json_path: Path) -> tuple[Path, Path, Path]:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    monitoring_csv = json_path.with_suffix(".csv")
    monitoring_table(report["products"]).to_csv(monitoring_csv, index=False, encoding="utf-8-sig")
    benchmark_rows = [
        {
            "product": item["product"],
            "champion": item["benchmark"]["champion"],
            "fold_count": item["benchmark"]["fold_count"],
            "test_rows": item["benchmark"]["test_rows"],
            "method": row["method"],
            "rank": row["rank"],
            "mae": row["mae"],
            "rmse": row["rmse"],
            "wape_pct": row["wape_pct"],
            "bias": row["bias_actual_minus_pred"],
        }
        for item in report["experiments"]
        for row in item["benchmark"]["ranking"]
    ]
    benchmark_csv = json_path.with_name(json_path.stem + "_experiments.csv")
    pd.DataFrame(benchmark_rows).to_csv(benchmark_csv, index=False, encoding="utf-8-sig")
    return json_path, monitoring_csv, benchmark_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Run StockSense 6.0 offline evaluation.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--output", type=Path, default=BASE_DIR / "artifacts" / "evaluation_report.json")
    args = parser.parse_args()
    report = evaluate_dataset(args.csv)
    json_file, csv_file, experiment_file = write_report(report, args.output)
    print(f"Evaluated {len(report['products'])} products")
    for record in report["experiments"]:
        best = record["benchmark"]["ranking"][0]
        print(f" - {record['product']}: champion={best['method']}, MAE={best['mae']:.2f}")
    print(f"JSON: {json_file}")
    print(f"Monitoring CSV: {csv_file}")
    print(f"Experiment CSV: {experiment_file}")


if __name__ == "__main__":
    main()
