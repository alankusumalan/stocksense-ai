"""StockSense AI 6.0: fair offline model comparisons and demo-only experiment log.

All candidate methods are scored on EXACTLY the same rolling backtest rows.
The SQLite log stores synthetic demo metrics only; no uploaded customer CSVs.
"""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from math import isfinite, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

METHODS = (
    ("Random Forest", "model_prediction"),
    ("Rata-rata 7 hari", "baseline_prediction"),
    ("Pola minggu lalu", "weekly_prediction"),
)
MAX_EXPERIMENTS = 200
_HASH_PATTERN = re.compile(r"^[a-f0-9]{64}$")


def compare_backtest_methods(analysis: dict) -> dict:
    """Rank three fixed candidate methods using identical chronological test rows.

    This is a *retrospective benchmark*, not a new validation on future data.
    """
    if not isinstance(analysis, dict) or "validation" not in analysis:
        raise ValueError("Hasil forecast belum memiliki data validation.")
    validation = analysis["validation"]
    columns = {"date", "actual", "fold", *(col for _, col in METHODS)}
    if not isinstance(validation, pd.DataFrame) or not columns.issubset(validation.columns):
        raise ValueError("Kolom backtest belum lengkap untuk eksperimen.")
    if validation.empty:
        raise ValueError("Backtest tidak boleh kosong.")

    dates = pd.to_datetime(validation["date"], errors="coerce")
    if dates.isna().any() or dates.duplicated().any() or not dates.is_monotonic_increasing:
        raise ValueError("Tanggal backtest harus unik, valid, dan berurutan.")
    actual = pd.to_numeric(validation["actual"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(actual).all() or np.any(actual < 0):
        raise ValueError("Nilai penjualan aktual backtest tidak valid.")
    fold_numbers = pd.to_numeric(validation["fold"], errors="coerce")
    if fold_numbers.isna().any() or not fold_numbers.eq(fold_numbers.astype(int)).all() or (fold_numbers < 1).any():
        raise ValueError("Penanda fold tidak valid.")

    ranked = []
    fold_rows = []
    for complexity_rank, (name, column) in enumerate(METHODS):
        preds = pd.to_numeric(validation[column], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(preds).all() or np.any(preds < 0):
            raise ValueError(f"Prediksi {name} tidak valid.")
        signed_error = actual - preds
        abs_error = np.abs(signed_error)
        mae = float(abs_error.mean())
        rmse = float(sqrt(np.square(signed_error).mean()))
        wape = None if float(actual.sum()) == 0 else float(abs_error.sum() / actual.sum() * 100)
        ranked.append({
            "method": name,
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
            "wape_pct": None if wape is None else round(wape, 4),
            "bias_actual_minus_pred": round(float(signed_error.mean()), 4),
            "_sort": (mae, complexity_rank),
        })
        for fold in sorted(fold_numbers.astype(int).unique()):
            mask = fold_numbers.to_numpy(dtype=int) == fold
            fold_rows.append({
                "fold": int(fold),
                "method": name,
                "mae": round(float(abs_error[mask].mean()), 4),
                "test_days": int(mask.sum()),
            })

    ranked.sort(key=lambda row: row["_sort"])
    for rank, record in enumerate(ranked, start=1):
        record.pop("_sort")
        record["rank"] = rank

    return {
        "champion": ranked[0]["method"],
        "candidate_count": len(ranked),
        "test_rows": int(len(validation)),
        "fold_count": int(fold_numbers.nunique()),
        "test_start": dates.iloc[0].date().isoformat(),
        "test_end": dates.iloc[-1].date().isoformat(),
        "ranking": ranked,
        "fold_metrics": fold_rows,
        "note": "Metode dibandingkan pada baris backtest yang sama. Tidak ada retraining/tuning pada data uji.",
    }


def experiment_table(report: dict) -> pd.DataFrame:
    """UI/export table containing only serializable benchmark results."""
    return pd.DataFrame([
        {
            "Peringkat": item["rank"],
            "Metode": item["method"],
            "MAE": item["mae"],
            "RMSE": item["rmse"],
            "WAPE (%)": item["wape_pct"],
            "Bias (aktual - prediksi)": item["bias_actual_minus_pred"],
        }
        for item in report["ranking"]
    ])


def _connect(path: str | Path) -> sqlite3.Connection:
    connection = sqlite3.connect(str(path), timeout=15.0)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA busy_timeout=15000")
    return connection


def init_experiment_db(path: str | Path) -> None:
    filepath = Path(path)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with closing(_connect(filepath)) as conn, conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS experiment_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                product TEXT NOT NULL,
                dataset_hash TEXT NOT NULL,
                app_version TEXT NOT NULL,
                champion TEXT NOT NULL,
                fold_count INTEGER NOT NULL,
                test_start TEXT NOT NULL,
                test_end TEXT NOT NULL,
                ranking_json TEXT NOT NULL
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_exp_product_id ON experiment_runs(product, id)")


def save_demo_experiment(path: str | Path, payload: dict) -> int:
    """Persist benchmark metadata for SYNTHETIC demo data only."""
    if not isinstance(payload, dict) or payload.get("source") != "Data demo":
        raise ValueError("Hanya eksperimen Data demo boleh disimpan ke database bersama.")
    product = payload.get("product")
    digest = payload.get("dataset_hash")
    report = payload.get("report")
    if not isinstance(product, str) or not (1 <= len(product.strip()) <= 120):
        raise ValueError("Nama produk eksperimen tidak valid.")
    if not isinstance(digest, str) or not _HASH_PATTERN.fullmatch(digest):
        raise ValueError("Hash dataset eksperimen tidak valid.")
    if not isinstance(report, dict) or not all(k in report for k in (
        "champion", "ranking", "fold_count", "test_start", "test_end"
    )):
        raise ValueError("Laporan eksperimen tidak lengkap.")
    if report["champion"] not in [name for name, _ in METHODS]:
        raise ValueError("Metode champion tidak dikenal.")
    if not isinstance(report["fold_count"], int) or isinstance(report["fold_count"], bool) or report["fold_count"] < 1:
        raise ValueError("Jumlah fold eksperimen harus positif.")
    for key in ("test_start", "test_end"):
        try:
            datetime.strptime(report[key], "%Y-%m-%d")
        except (TypeError, ValueError) as exc:
            raise ValueError("Tanggal eksperimen harus YYYY-MM-DD.") from exc
    if not isinstance(report["ranking"], list) or len(report["ranking"]) != len(METHODS):
        raise ValueError("Peringkat eksperimen harus memuat tiga metode.")
    try:
        serialized = json.dumps(report["ranking"], ensure_ascii=False, allow_nan=False)
    except (ValueError, TypeError) as exc:
        raise ValueError("Metrik eksperimen tidak dapat disimpan sebagai JSON.") from exc
    if len(serialized) > 10_000:
        raise ValueError("Data eksperimen terlalu besar.")

    init_experiment_db(path)
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with closing(_connect(path)) as conn, conn:
        cursor = conn.execute("""
            INSERT INTO experiment_runs
            (created_at, product, dataset_hash, app_version, champion,
             fold_count, test_start, test_end, ranking_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            created_at, product.strip(), digest, "6.0", report["champion"],
            int(report["fold_count"]), report["test_start"], report["test_end"], serialized,
        ))
        return int(cursor.lastrowid)


def list_demo_experiments(path: str | Path, limit: int = MAX_EXPERIMENTS) -> list[dict]:
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_EXPERIMENTS:
        raise ValueError("Limit eksperimen harus antara 1 dan 200.")
    init_experiment_db(path)
    with closing(_connect(path)) as conn:
        rows = conn.execute("""
            SELECT id, created_at, product, dataset_hash, app_version,
                   champion, fold_count, test_start, test_end, ranking_json
            FROM experiment_runs ORDER BY id DESC LIMIT ?
        """, (limit,)).fetchall()
    return [{
        "id": int(row["id"]),
        "created_at": row["created_at"],
        "product": row["product"],
        "dataset_hash": row["dataset_hash"],
        "app_version": row["app_version"],
        "champion": row["champion"],
        "fold_count": int(row["fold_count"]),
        "test_start": row["test_start"],
        "test_end": row["test_end"],
        "ranking": json.loads(row["ranking_json"]),
    } for row in rows]
