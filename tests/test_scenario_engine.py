import unittest

import pandas as pd

from scenario_engine import compare_scenarios, scenario_table


class ScenarioTests(unittest.TestCase):
    def setUp(self):
        self.forecast = pd.DataFrame({
            "date": pd.date_range("2027-01-01", periods=14, freq="D"),
            "predicted_units": [10.0] * 14,
        })
        self.validation = pd.DataFrame({
            "actual": [10, 11, 9, 12, 8, 10],
            "model_prediction": [10, 10, 10, 10, 10, 10],
        })
        self.config = dict(
            on_hand=20, on_order=0, backorders=0,
            lead_time_days=7, review_days=7, lead_time_std_days=1.0,
            unit_purchase_cost=100_000,
            unit_holding_cost_month=1000,
            purchasing_budget=20_000_000,
        )

    def test_four_service_levels(self):
        records = compare_scenarios(self.forecast, self.validation, **self.config)
        self.assertEqual([r["Service level (%)"] for r in records], [90, 95, 98, 99])

    def test_safety_stock_monotonic(self):
        records = compare_scenarios(self.forecast, self.validation, **self.config)
        safety = [r["Safety stock (unit)"] for r in records]
        self.assertEqual(safety, sorted(safety))

    def test_order_monotonic(self):
        records = compare_scenarios(self.forecast, self.validation, **self.config)
        orders = [r["Usulan order (unit)"] for r in records]
        self.assertEqual(orders, sorted(orders))

    def test_budget_status(self):
        settings = {**self.config, "purchasing_budget": 0}
        records = compare_scenarios(self.forecast, self.validation, **settings)
        self.assertFalse(records[0]["Dalam budget"])

    def test_zero_costs(self):
        settings = {**self.config, "unit_purchase_cost": 0, "unit_holding_cost_month": 0}
        records = compare_scenarios(self.forecast, self.validation, **settings)
        self.assertTrue(all(r["Modal pemesanan (Rp)"] == 0 for r in records))

    def test_invalid_money(self):
        for value in (-1, float("nan"), float("inf"), "abc"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    compare_scenarios(self.forecast, self.validation, **{**self.config, "unit_purchase_cost": value})

    def test_incomplete_forecast(self):
        with self.assertRaises(ValueError):
            compare_scenarios(self.forecast.head(5), self.validation, **self.config)

    def test_table(self):
        self.assertEqual(len(scenario_table(compare_scenarios(self.forecast, self.validation, **self.config))), 4)

    def test_on_order_reduces_order_quantity(self):
        first = compare_scenarios(self.forecast, self.validation, **self.config)[0]["Usulan order (unit)"]
        second = compare_scenarios(self.forecast, self.validation, **{**self.config, "on_order": 20})[0]["Usulan order (unit)"]
        self.assertLessEqual(second, first)


if __name__ == "__main__":
    unittest.main()
