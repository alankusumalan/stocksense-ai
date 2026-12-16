import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from experiment_engine import (
    compare_backtest_methods,
    experiment_table,
    init_experiment_db,
    list_demo_experiments,
    save_demo_experiment,
)


def sample_analysis():
    return {"validation": pd.DataFrame({
        "fold": [1, 1, 2, 2],
        "date": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"]),
        "actual": [10, 12, 9, 11],
        "model_prediction": [10, 12, 9, 11],
        "baseline_prediction": [8, 8, 8, 8],
        "weekly_prediction": [9, 10, 10, 9],
    })}


class ExperimentTests(unittest.TestCase):
    def test_champion_deterministic(self):
        report = compare_backtest_methods(sample_analysis())
        self.assertEqual(report["champion"], "Random Forest")
        self.assertEqual(report["ranking"][0]["mae"], 0)
        self.assertEqual(report["test_rows"], 4)
        self.assertEqual(report["fold_count"], 2)

    def test_ranked_all_methods(self):
        report = compare_backtest_methods(sample_analysis())
        self.assertEqual({r["method"] for r in report["ranking"]}, {
            "Random Forest", "Rata-rata 7 hari", "Pola minggu lalu"})
        self.assertEqual(len(report["fold_metrics"]), 6)

    def test_equal_baselines_tie_break_stable(self):
        analysis = sample_analysis()
        analysis["validation"]["model_prediction"] = [7, 7, 7, 7]
        analysis["validation"]["baseline_prediction"] = [10, 12, 9, 11]
        analysis["validation"]["weekly_prediction"] = [10, 12, 9, 11]
        report = compare_backtest_methods(analysis)
        self.assertEqual(report["champion"], "Rata-rata 7 hari")

    def test_wape_zero_total(self):
        analysis = sample_analysis()
        analysis["validation"]["actual"] = 0
        report = compare_backtest_methods(analysis)
        self.assertTrue(all(r["wape_pct"] is None for r in report["ranking"]))
        json.dumps(report, allow_nan=False)

    def test_reject_nan_predictions(self):
        analysis = sample_analysis()
        analysis["validation"].loc[0, "model_prediction"] = np.nan
        with self.assertRaises(ValueError):
            compare_backtest_methods(analysis)

    def test_reject_duplicate_dates(self):
        analysis = sample_analysis()
        analysis["validation"].loc[1, "date"] = analysis["validation"].loc[0, "date"]
        with self.assertRaises(ValueError):
            compare_backtest_methods(analysis)

    def test_reject_missing_column(self):
        analysis = sample_analysis()
        analysis["validation"] = analysis["validation"].drop(columns="weekly_prediction")
        with self.assertRaises(ValueError):
            compare_backtest_methods(analysis)

    def test_table_format(self):
        self.assertEqual(len(experiment_table(compare_backtest_methods(sample_analysis()))), 3)

    def test_demo_registry_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "sub" / "experiments.sqlite"
            report = compare_backtest_methods(sample_analysis())
            payload = {"source": "Data demo", "product": "Botol", "dataset_hash": "a" * 64, "report": report}
            identifier = save_demo_experiment(db, payload)
            rows = list_demo_experiments(db)
            self.assertEqual(identifier, 1)
            self.assertEqual(rows[0]["champion"], "Random Forest")
            self.assertEqual(rows[0]["ranking"][0]["mae"], 0)
            init_experiment_db(db)
            self.assertEqual(len(list_demo_experiments(db)), 1)

    def test_no_uploaded_user_data_in_shared_db(self):
        with tempfile.TemporaryDirectory() as directory:
            payload = {"source": "Upload CSV saya", "product": "Sensitive", "dataset_hash": "a"*64,
                       "report": compare_backtest_methods(sample_analysis())}
            with self.assertRaises(ValueError):
                save_demo_experiment(Path(directory) / "log.sqlite", payload)

    def test_reject_bad_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            payload = {"source": "Data demo", "product": "Botol", "dataset_hash": "invalid",
                       "report": compare_backtest_methods(sample_analysis())}
            with self.assertRaises(ValueError):
                save_demo_experiment(Path(directory) / "log.sqlite", payload)

    def test_reject_invalid_registry_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                list_demo_experiments(Path(directory) / "log.sqlite", 0)


if __name__ == "__main__":
    unittest.main()
