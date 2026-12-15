"""Reproducible offline ML evaluation using the included synthetic CSV.

Run: python -m scripts.evaluate_demo --output artifacts/evaluation_report.json
No network calls, secrets, persistence DB, or Streamlit are required.
"""
from __future__ import annotations

import argparse
import json
from datetime import date, timezone, datetime
from pathlib import Path

import pandas as pd

from forecast_engine import evaluate_and_forecast, prepare_sales_data
from monitoring_engine import assess_product_monitoring, monitoring_table

BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CSV = BASE_DIR / "sample_data" / "sales_history.csv"


def evaluate_dataset(csv_path: Path, reference_date: date | None = None) -> dict:
    data = prepare_sales_data(pd.read_csv(csv_path))
    records = []
    for name, group in data.groupby("product", sort=True):
        result = evaluate_and_forecast(group, horizon=14)
        record = assess_product_monitoring(
            group, result,
            as_of=reference_date or date.today(),
            stale_after_days=30,
            max_wape_pct=30.0,
            demand_shift_pct=35.0,
        )
        records.append(record)
    return {
        "project": "StockSense AI",
        "version": "5.0",
        "evaluation_type": "offline rolling-origin backtest on synthetic data",
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": str(csv_path.name),
        "products": records,
        "limitations": [
            "Not real-time monitoring. No future ground truth is available.",
            "Staleness is assessed relative to the evaluation date.",
            "Demand shift is a descriptive average comparison, not proven model drift.",
            "An alert is not a deployment blocker; review context before decisions.",
        ],
    }


def write_report(report: dict, json_path: Path) -> tuple[Path, Path]:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    csv_path = json_path.with_suffix(".csv")
    monitoring_table(report["products"]).to_csv(csv_path, index=False, encoding="utf-8-sig")
    return json_path, csv_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run reproducible StockSense AI demo evaluations.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--output", type=Path, default=BASE_DIR / "artifacts" / "evaluation_report.json")
    args = parser.parse_args()
    report = evaluate_dataset(args.csv)
    json_file, csv_file = write_report(report, args.output)
    print(f"Evaluated {len(report['products'])} demo products")
    for record in report["products"]:
        print(f" - {record['product']}: MAE={record['mae_random_forest']:.2f}, warnings={len(record['alerts'])}")
    print(f"JSON: {json_file}")
    print(f"CSV:  {csv_file}")


if __name__ == "__main__":
    main()
