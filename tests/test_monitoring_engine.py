"""Deterministic monitoring checks with no external services or model training."""
import unittest

import pandas as pd

from monitoring_engine import assess_product_monitoring, monitoring_table


class TestMonitoringEngine(unittest.TestCase):
    def setUp(self):
        self.sales = pd.DataFrame({
            "product": ["Demo"] * 84,
            "date": pd.date_range("2026-09-01", periods=84, freq="D"),
            "units_sold": [10] * 84,
        })
        self.validation = pd.DataFrame({
            "actual": [10, 20, 10, 20],
            "model_prediction": [9, 21, 11, 19],
        })
        self.analysis = {
            "fold_count": 2,
            "model_mae": 1.0,
            "baseline_mae": 2.0,
            "weekly_mae": 3.0,
            "wape": 100 / 60 * 4,  # 4 errors / 60 actual * 100 = 6.666...%
            "validation": self.validation,
        }

    def run_monitor(self, **kwargs):
        return assess_product_monitoring(
            self.sales, self.analysis,
            as_of="2026-11-23", **kwargs
        )

    def test_healthy_reference(self):
        r = self.run_monitor()
        self.assertEqual(r["data_age_days"], 0)
        self.assertEqual(r["status"], "Tidak ada peringatan ambang demo")
        self.assertEqual(r["alerts"], [])

    def test_staleness_warning(self):
        r = assess_product_monitoring(self.sales, self.analysis, as_of="2027-02-01")
        self.assertEqual(r["status"], "Perlu ditinjau")
        self.assertTrue(any("historis" in flag for flag in r["alerts"]))

    def test_future_data_warning(self):
        r = assess_product_monitoring(self.sales, self.analysis, as_of="2026-11-01")
        self.assertLess(r["data_age_days"], 0)
        self.assertTrue(any("masa depan" in flag for flag in r["alerts"]))

    def test_baseline_beats_random_forest(self):
        self.analysis["baseline_mae"] = 0.5
        r = self.run_monitor()
        self.assertTrue(any("baseline terbaik" in flag for flag in r["alerts"]))

    def test_wape_threshold_warning(self):
        r = self.run_monitor(max_wape_pct=5)
        self.assertTrue(any("WAPE backtest" in flag for flag in r["alerts"]))

    def test_demand_shift_warning(self):
        self.sales.loc[self.sales.index[-28:], "units_sold"] = 20
        r = self.run_monitor(demand_shift_pct=50)
        self.assertAlmostEqual(r["recent_demand_change_pct"], 100.0)
        self.assertTrue(any("28 hari terbaru" in flag for flag in r["alerts"]))

    def test_wape_none_when_zero_actual(self):
        self.analysis["validation"] = pd.DataFrame({
            "actual": [0, 0, 0], "model_prediction": [1, 0, 1]
        })
        self.analysis["wape"] = None
        r = self.run_monitor()
        self.assertIsNone(r["wape_pct"])
        self.assertTrue(any("tidak tersedia" in flag for flag in r["alerts"]))

    def test_zero_comparison_period(self):
        self.sales.loc[self.sales.index[-56:-28], "units_sold"] = 0
        r = self.run_monitor()
        self.assertIsNone(r["recent_demand_change_pct"])
        self.assertTrue(any("Tidak dapat" in flag for flag in r["alerts"]))

    def test_missing_schema(self):
        with self.assertRaisesRegex(ValueError, "forecast_engine"):
            assess_product_monitoring(self.sales, {}, as_of="2026-11-23")

    def test_invalid_dates(self):
        bad = self.sales.drop(index=self.sales.index[-20])
        with self.assertRaisesRegex(ValueError, "berurutan"):
            assess_product_monitoring(bad, self.analysis, as_of="2026-11-23")

    def test_multiple_products_not_accepted(self):
        bad = self.sales.copy()
        bad.loc[0, "product"] = "Another"
        with self.assertRaisesRegex(ValueError, "satu produk"):
            assess_product_monitoring(bad, self.analysis, as_of="2026-11-23")

    def test_negative_threshold(self):
        with self.assertRaisesRegex(ValueError, "nonnegatif"):
            self.run_monitor(max_wape_pct=-5)

    def test_mismatched_wape(self):
        self.analysis["wape"] = 55
        with self.assertRaisesRegex(ValueError, "tidak cocok"):
            self.run_monitor()

    def test_monitoring_table_empty(self):
        self.assertTrue(monitoring_table([]).empty)

    def test_monitoring_table_one(self):
        table = monitoring_table([self.run_monitor()])
        self.assertEqual(table.iloc[0]["Produk"], "Demo")
        self.assertEqual(int(table.iloc[0]["Peringatan"]), 0)


if __name__ == "__main__":
    unittest.main()
