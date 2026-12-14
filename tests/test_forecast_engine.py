"""Unit and pipeline tests. Run: python -m unittest discover -s tests -v"""

import unittest
from pathlib import Path

import pandas as pd

from forecast_engine import (
    evaluate_and_forecast,
    features_from_history,
    prepare_sales_data,
    reorder_quantity,
)


class ValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        csv_file = Path(__file__).resolve().parents[1] / "sample_data" / "sales_history.csv"
        cls.raw = pd.read_csv(csv_file)
        cls.valid = prepare_sales_data(cls.raw)

    def test_valid_dataset(self):
        self.assertEqual(len(self.valid), 1095)
        self.assertEqual(len(self.valid["product"].unique()), 3)

    def test_missing_column(self):
        with self.assertRaisesRegex(ValueError, "Kolom wajib"):
            prepare_sales_data(self.raw.drop(columns=["units_sold"]))

    def test_negative_units(self):
        invalid = self.raw.copy()
        invalid.loc[0, "units_sold"] = -2
        with self.assertRaisesRegex(ValueError, "nonnegatif"):
            prepare_sales_data(invalid)

    def test_duplicate_day(self):
        invalid = pd.concat([self.raw, self.raw.iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "ganda"):
            prepare_sales_data(invalid)

    def test_missing_day(self):
        invalid = self.raw.drop(index=[15])
        with self.assertRaisesRegex(ValueError, "hilang"):
            prepare_sales_data(invalid)

    def test_fractional_units(self):
        invalid = self.raw.copy()
        invalid["units_sold"] = invalid["units_sold"].astype(float)
        invalid.loc[0, "units_sold"] = 1.5
        with self.assertRaisesRegex(ValueError, "bulat"):
            prepare_sales_data(invalid)

    def test_features_only_past_history(self):
        history = list(range(1, 36))
        features = features_from_history(history, pd.Timestamp("2026-11-30"))
        self.assertEqual(features["lag_1"], 35)
        self.assertEqual(features["lag_7"], 29)
        self.assertEqual(features["lag_14"], 22)

    def test_reorder_calculation(self):
        self.assertEqual(reorder_quantity(100.2, 60, 10), 51)
        self.assertEqual(reorder_quantity(20, 100, 5), 0)

    def test_pipeline_dates_and_nonnegative_predictions(self):
        product = self.valid.loc[self.valid["product"] == "Tas Daypack 20L"]
        result = evaluate_and_forecast(product, horizon=40)
        self.assertEqual(result["fold_count"], 3)
        self.assertEqual(len(result["validation"]), 84)
        self.assertEqual(len(result["future"]), 40)
        self.assertTrue((result["future"]["predicted_units"] >= 0).all())
        self.assertEqual(
            result["validation"]["date"].min(), product["date"].iloc[-84]
        )
        self.assertEqual(
            result["future"]["date"].min(),
            product["date"].iloc[-1] + pd.Timedelta(days=1),
        )

    def test_small_dataset_uses_one_fold(self):
        product = self.valid.loc[self.valid["product"] == "Tas Daypack 20L"].head(120)
        result = evaluate_and_forecast(product, horizon=7)
        self.assertEqual(result["fold_count"], 1)
        self.assertEqual(len(result["validation"]), 28)

    def test_fold_train_ends_before_test_start(self):
        product = self.valid.loc[self.valid["product"] == "Jaket Hujan"]
        folds = evaluate_and_forecast(product)["folds"]
        self.assertTrue((folds["train_until"] < folds["test_start"]).all())
        self.assertTrue((folds["test_start"] <= folds["test_end"]).all())

    def test_last_fold_does_not_use_its_actual_sales_as_features(self):
        product = self.valid.loc[self.valid["product"] == "Tas Daypack 20L"].copy()
        original = evaluate_and_forecast(product, horizon=1)
        modified = product.copy()
        modified.loc[modified.index[-28:], "units_sold"] = 0
        changed = evaluate_and_forecast(modified, horizon=1)
        a = original["validation"].query("fold == 3")["model_prediction"].tolist()
        b = changed["validation"].query("fold == 3")["model_prediction"].tolist()
        for left, right in zip(a, b):
            self.assertAlmostEqual(left, right, places=7)


if __name__ == "__main__":
    unittest.main()
