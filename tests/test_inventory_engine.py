"""Deterministic tests for StockSense AI 3.0 inventory policy."""

import unittest

import numpy as np
import pandas as pd

from inventory_engine import calculate_inventory_plan


class InventoryEngineTests(unittest.TestCase):
    def setUp(self):
        self.forecast = pd.DataFrame({
            "date": pd.date_range("2026-12-01", periods=45, freq="D"),
            "predicted_units": [10.0] * 45,
        })
        self.validation = pd.DataFrame({
            "actual": [8.0, 9.0, 11.0, 12.0] * 7,
            "model_prediction": [10.0] * 28,
        })
        self.kwargs = {
            "on_hand": 80,
            "on_order": 0,
            "backorders": 0,
            "lead_time_days": 7,
            "review_days": 7,
            "service_level": 95,
            "lead_time_std_days": 1.0,
        }

    def plan(self, **changes):
        return calculate_inventory_plan(
            self.forecast,
            self.validation,
            **{**self.kwargs, **changes},
        )

    def test_core_formula(self):
        result = self.plan()
        self.assertEqual(result["expected_lead_demand"], 70)
        self.assertEqual(result["expected_coverage_demand"], 140)
        self.assertEqual(result["inventory_position"], 80)
        self.assertEqual(result["reorder_point"], 70 + result["safety_stock"])
        self.assertEqual(result["order_up_to"], 140 + result["target_safety_stock"])

    def test_no_order_above_reorder_point(self):
        result = self.plan(on_hand=500)
        self.assertFalse(result["should_reorder"])
        self.assertEqual(result["recommended_order"], 0)

    def test_order_when_below_reorder_point(self):
        result = self.plan(on_hand=0)
        self.assertTrue(result["should_reorder"])
        self.assertEqual(result["recommended_order"], result["order_up_to"])

    def test_inbound_inventory_reduces_order(self):
        without = self.plan(on_hand=0, on_order=0)
        with_inbound = self.plan(on_hand=0, on_order=15)
        self.assertEqual(without["recommended_order"] - with_inbound["recommended_order"], 15)
        self.assertEqual(with_inbound["inventory_position"], 15)

    def test_backorders_reduce_position(self):
        result = self.plan(on_hand=20, on_order=10, backorders=50)
        self.assertEqual(result["inventory_position"], -20)
        self.assertEqual(result["recommended_order"], result["order_up_to"] + 20)

    def test_higher_service_level_more_safety(self):
        a = self.plan(service_level=90)
        b = self.plan(service_level=99)
        self.assertGreater(b["safety_stock"], a["safety_stock"])
        self.assertGreaterEqual(b["reorder_point"], a["reorder_point"])

    def test_lead_time_variation_more_safety(self):
        a = self.plan(lead_time_std_days=0)
        b = self.plan(lead_time_std_days=3)
        self.assertGreater(b["safety_stock"], a["safety_stock"])

    def test_higher_lead_time_more_expected_demand(self):
        a = self.plan(lead_time_days=2)
        b = self.plan(lead_time_days=14)
        self.assertEqual(a["expected_lead_demand"], 20)
        self.assertEqual(b["expected_lead_demand"], 140)

    def test_zero_demand_no_unneeded_order(self):
        zero_forecast = self.forecast.copy()
        zero_forecast["predicted_units"] = 0.0
        zero_validation = pd.DataFrame({"actual": [0.0, 0.0], "model_prediction": [0.0, 0.0]})
        result = calculate_inventory_plan(zero_forecast, zero_validation, **{**self.kwargs, "on_hand": 0})
        self.assertEqual(result["reorder_point"], 0)
        self.assertEqual(result["recommended_order"], 0)
        self.assertFalse(result["should_reorder"])

    def test_insufficient_forecast_horizon(self):
        with self.assertRaisesRegex(ValueError, "mencakup"):
            calculate_inventory_plan(self.forecast.head(10), self.validation, **self.kwargs)

    def test_invalid_service_level(self):
        with self.assertRaisesRegex(ValueError, "Service level"):
            self.plan(service_level=97)

    def test_negative_stock(self):
        with self.assertRaisesRegex(ValueError, "negatif"):
            self.plan(on_hand=-1)

    def test_no_fractional_units(self):
        with self.assertRaisesRegex(ValueError, "bulat"):
            self.plan(on_order=1.5)

    def test_nan_prediction(self):
        invalid = self.forecast.copy()
        invalid.loc[5, "predicted_units"] = np.nan
        with self.assertRaisesRegex(ValueError, "tidak valid"):
            calculate_inventory_plan(invalid, self.validation, **self.kwargs)

    def test_discontinuous_dates(self):
        invalid = self.forecast.copy()
        invalid.loc[1, "date"] += pd.Timedelta(days=1)
        with self.assertRaisesRegex(ValueError, "ganda|berurutan"):
            calculate_inventory_plan(invalid, self.validation, **self.kwargs)

    def test_missing_actual(self):
        with self.assertRaisesRegex(ValueError, "tidak lengkap"):
            calculate_inventory_plan(self.forecast, self.validation.drop(columns=["actual"]), **self.kwargs)


if __name__ == "__main__":
    unittest.main()
