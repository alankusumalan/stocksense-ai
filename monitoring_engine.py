"""StockSense AI 5.0: explainable offline monitoring checks (not live production monitoring).

Assesses data recency, a simple recent-demand-shift indicator, and chronological
backtest quality. Alerts are diagnostic thresholds, NOT proofs of true model drift.
"""
from __future__ import annotations

from datetime import date, datetime
from math import isfinite

import numpy as np
import pandas as pd


def _nonnegative_float(value: float, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} harus berupa angka nonnegatif.")
    try:
        parsed = float(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{name} harus berupa angka nonnegatif.") from exc
    if not isfinite(parsed) or parsed < 0:
        raise ValueError(f"{name} harus berupa angka nonnegatif.")
    return parsed


def assess_product_monitoring(
    product_data: pd.DataFrame,
    analysis: dict,
    *,
    as_of: date | datetime | pd.Timestamp | str | None = None,
    stale_after_days: int = 30,
    max_wape_pct: float = 30.0,
    demand_shift_pct: float = 35.0,
) -> dict:
    """Return JSON-safe metadata/alerts for one product.

    A shift in recent demand is an unadjusted signal (seasonality/promotions may
    explain it). Backtest metrics are offline evaluations, not live accuracy.
    """
    if type(stale_after_days) is not int or not 1 <= stale_after_days <= 3650:
        raise ValueError("Batas usia data harus bilangan bulat 1 sampai 3650 hari.")
    max_wape_pct = _nonnegative_float(max_wape_pct, "Batas WAPE")
    demand_shift_pct = _nonnegative_float(demand_shift_pct, "Batas perubahan permintaan")
    if not isinstance(product_data, pd.DataFrame) or not {"date", "product", "units_sold"}.issubset(product_data):
        raise ValueError("Data produk harus memiliki date, product, dan units_sold.")
    if not isinstance(analysis, dict) or not {"fold_count", "model_mae", "baseline_mae", "weekly_mae", "wape", "validation"}.issubset(analysis):
        raise ValueError("Hasil analisis belum sesuai dengan forecast_engine versi terbaru.")
    series = product_data.sort_values("date").copy()
    if len(series) < 56 or series["product"].nunique() != 1:
        raise ValueError("Monitoring memerlukan minimal 56 hari dari satu produk.")
    dates = pd.to_datetime(series["date"], errors="coerce")
    values = pd.to_numeric(series["units_sold"], errors="coerce").to_numpy(dtype=float)
    if dates.isna().any() or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Tanggal atau jumlah penjualan tidak valid.")
    if not dates.is_unique or not dates.is_monotonic_increasing or not dates.diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError("Tanggal produk harus unik dan berurutan harian.")
    ref_date = pd.Timestamp(as_of).normalize() if as_of is not None else pd.Timestamp.now().normalize()
    if pd.isna(ref_date) or ref_date.tzinfo is not None:
        raise ValueError("Tanggal referensi harus valid dan tanpa zona waktu.")
    final_date = dates.iloc[-1].normalize()
    data_age_days = int((ref_date - final_date).days)

    metrics = {}
    for key in ("model_mae", "baseline_mae", "weekly_mae"):
        metrics[key] = _nonnegative_float(analysis[key], key)
    folds = analysis["fold_count"]
    if isinstance(folds, bool) or not isinstance(folds, (int, np.integer)) or int(folds) < 1:
        raise ValueError("fold_count harus bilangan bulat positif.")
    validation = analysis["validation"]
    if not isinstance(validation, pd.DataFrame) or not {"actual", "model_prediction"}.issubset(validation):
        raise ValueError("Data backtest tidak lengkap.")
    actual = pd.to_numeric(validation["actual"], errors="coerce").to_numpy(dtype=float)
    predicted = pd.to_numeric(validation["model_prediction"], errors="coerce").to_numpy(dtype=float)
    if len(actual) == 0 or not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Nilai backtest tidak valid.")
    if np.any(actual < 0) or np.any(predicted < 0):
        raise ValueError("Unit backtest harus nonnegatif.")
    derived_wape = float(np.abs(actual - predicted).sum() / actual.sum() * 100) if actual.sum() else None
    # Recalculate WAPE from the actual backtest rows to avoid mismatched cached metrics.
    given_wape = analysis["wape"]
    if given_wape is not None and not isfinite(float(given_wape)):
        raise ValueError("WAPE tidak valid.")
    if given_wape is not None and derived_wape is None:
        raise ValueError("WAPE harus None jika total aktual nol.")
    if given_wape is not None and derived_wape is not None and abs(float(given_wape) - derived_wape) > 1e-4:
        raise ValueError("WAPE tidak cocok dengan data backtest.")

    prev_mean = float(values[-56:-28].mean())
    recent_mean = float(values[-28:].mean())
    if prev_mean == 0:
        demand_change = 0.0 if recent_mean == 0 else None
    else:
        demand_change = float((recent_mean - prev_mean) / prev_mean * 100)

    baseline_best = min(metrics["baseline_mae"], metrics["weekly_mae"])
    model_mae = metrics["model_mae"]
    flags = []
    if data_age_days < 0:
        flags.append("Tanggal akhir dataset berada di masa depan terhadap tanggal referensi.")
    elif data_age_days > stale_after_days:
        flags.append(f"Data historis sudah {data_age_days} hari sejak observasi terakhir.")
    if model_mae > baseline_best + 1e-9:
        flags.append("MAE Random Forest lebih buruk daripada baseline terbaik.")
    if derived_wape is None:
        flags.append("WAPE tidak tersedia karena total penjualan aktual pada backtest adalah nol.")
    elif derived_wape > max_wape_pct:
        flags.append(f"WAPE backtest {derived_wape:.1f}% melebihi batas {max_wape_pct:g}%.")
    if demand_change is None:
        flags.append("Tidak dapat menghitung perubahan relatif: rata-rata 28 hari sebelumnya nol.")
    elif abs(demand_change) > demand_shift_pct:
        flags.append(
            f"Rata-rata penjualan 28 hari terbaru berubah {demand_change:+.1f}% "
            f"dibanding 28 hari sebelumnya (batas ±{demand_shift_pct:g}%)."
        )

    return {
        "product": str(series["product"].iloc[0]),
        "last_observation": final_date.date().isoformat(),
        "reference_date": ref_date.date().isoformat(),
        "data_age_days": data_age_days,
        "days_of_history": int(len(series)),
        "fold_count": int(folds),
        "mae_random_forest": round(model_mae, 4),
        "mae_avg7": round(metrics["baseline_mae"], 4),
        "mae_weekly": round(metrics["weekly_mae"], 4),
        "wape_pct": None if derived_wape is None else round(derived_wape, 3),
        "previous_28d_avg": round(prev_mean, 3),
        "recent_28d_avg": round(recent_mean, 3),
        "recent_demand_change_pct": None if demand_change is None else round(demand_change, 3),
        "best_baseline_mae": round(baseline_best, 4),
        "status": "Perlu ditinjau" if flags else "Tidak ada peringatan ambang demo",
        "alerts": flags,
        "thresholds": {
            "stale_after_days": stale_after_days,
            "max_wape_pct": max_wape_pct,
            "demand_shift_pct": demand_shift_pct,
        },
    }


def monitoring_table(records: list[dict]) -> pd.DataFrame:
    """Make a concise summary for UI/CSV. Does not aggregate incomparable MAEs."""
    fields = ["Produk", "MAE RF", "MAE Baseline Terbaik", "WAPE (%)", "Usia Data (hari)", "Perubahan 28h (%)", "Peringatan", "Status"]
    if not records:
        return pd.DataFrame(columns=fields)
    rows = []
    for r in records:
        rows.append({
            "Produk": r["product"],
            "MAE RF": r["mae_random_forest"],
            "MAE Baseline Terbaik": r["best_baseline_mae"],
            "WAPE (%)": r["wape_pct"],
            "Usia Data (hari)": r["data_age_days"],
            "Perubahan 28h (%)": r["recent_demand_change_pct"],
            "Peringatan": len(r["alerts"]),
            "Status": r["status"],
        })
    return pd.DataFrame(rows, columns=fields)
