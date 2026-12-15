"""Automated tests for v4 SQLite snapshots using isolated temporary files."""

import tempfile
import unittest
from pathlib import Path

from db_engine import dashboard_rows, init_db, latest_by_product, list_runs, save_run


class SQLiteEngineTests(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        self.db_path = Path(self.work.name) / "nested" / "demo.db"
        self.payload = {
            "source": "Data demo",
            "product": "Botol Minum Outdoor",
            "data_hash": "a" * 64,
            "history_end": "2026-11-30",
            "settings": {"on_hand": 80, "lead_time": 7},
            "metrics": {
                "model_mae": 3.8, "baseline_mae": 4.5,
                "weekly_mae": 3.7, "fold_count": 3, "best_method": "Pola Mingguan",
            },
            "plan": {
                "inventory_position": 80,
                "reorder_point": 250,
                "recommended_order": 375,
                "safety_stock": 50,
                "should_reorder": True,
            },
        }

    def test_create_db_idempotent(self):
        init_db(self.db_path)
        init_db(self.db_path)
        self.assertTrue(self.db_path.is_file())
        self.assertEqual(list_runs(self.db_path), [])

    def test_save_and_read(self):
        run_id = save_run(self.db_path, self.payload)
        self.assertGreater(run_id, 0)
        runs = list_runs(self.db_path)
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0]["id"], run_id)
        self.assertEqual(runs[0]["plan"]["recommended_order"], 375)

    def test_latest_runs_per_product(self):
        save_run(self.db_path, self.payload)
        newer = {**self.payload, "plan": {**self.payload["plan"], "recommended_order": 150}}
        save_run(self.db_path, newer)
        other = {**self.payload, "product": "Jaket Hujan"}
        save_run(self.db_path, other)
        selected = latest_by_product(list_runs(self.db_path))
        self.assertEqual(len(selected), 2)
        botol = next(x for x in selected if x["product"] == "Botol Minum Outdoor")
        self.assertEqual(botol["plan"]["recommended_order"], 150)

    def test_filter_data_hash(self):
        save_run(self.db_path, self.payload)
        other = {**self.payload, "product": "Jaket Hujan", "data_hash": "b" * 64}
        save_run(self.db_path, other)
        filtered = latest_by_product(list_runs(self.db_path), data_hash="a" * 64)
        self.assertEqual(len(filtered), 1)

    def test_reject_uploaded_data(self):
        with self.assertRaises(ValueError):
            save_run(self.db_path, {**self.payload, "source": "Upload CSV saya"})

    def test_reject_bad_hash(self):
        with self.assertRaises(ValueError):
            save_run(self.db_path, {**self.payload, "data_hash": "nope"})

    def test_reject_incomplete_plan(self):
        with self.assertRaises(ValueError):
            save_run(self.db_path, {**self.payload, "plan": {"reorder_point": 10}})

    def test_reject_nan(self):
        metrics = {**self.payload["metrics"], "model_mae": float("nan")}
        with self.assertRaises(ValueError):
            save_run(self.db_path, {**self.payload, "metrics": metrics})

    def test_dashboard_summary(self):
        save_run(self.db_path, self.payload)
        summary = dashboard_rows(latest_by_product(list_runs(self.db_path)))
        self.assertEqual(summary[0]["Stok tersedia"], 80)
        self.assertEqual(summary[0]["Status"], "Perlu restock")

    def test_limit_validation(self):
        for n in (0, -1, 501, 1.5, True):
            with self.assertRaises(ValueError):
                list_runs(self.db_path, n)

    def test_sql_injection_is_ordinary_text(self):
        injection = "A'); DROP TABLE inventory_runs; --"
        save_run(self.db_path, {**self.payload, "product": injection})
        self.assertEqual(list_runs(self.db_path)[0]["product"], injection)
        self.assertEqual(len(list_runs(self.db_path)), 1)


if __name__ == "__main__":
    unittest.main()
