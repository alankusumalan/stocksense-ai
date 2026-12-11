"""StockSense AI v0.2: validated daily sales + rolling-origin forecasting.

The app does not send user data to an external API. It fits local models.
"""

from __future__ import annotations

from math import ceil, isfinite
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

REQUIRED_COLUMNS = ("date", "product", "units_sold")
MIN_DAYS = 120
HOLDOUT_DAYS = 28
MAX_BACKTEST_FOLDS = 3
MIN_INITIAL_TRAIN = 90
MIN_HISTORY = 28
FEATURE_COLUMNS = (
    "lag_1", "lag_7", "lag_14", "mean_7", "mean_14",
    "std_7", "day_of_week", "day_of_month", "month", "is_weekend"
)


def prepare_sales_data(data: pd.DataFrame) -> pd.DataFrame:
    """Validate a daily CSV; never silently treat missing dates as zero sales."""
    if not isinstance(data, pd.DataFrame):
        raise ValueError("Input harus berupa tabel CSV.")

    clean = data.copy()
    clean.columns = [str(col).strip().lower() for col in clean.columns]
    missing = set(REQUIRED_COLUMNS).difference(clean.columns)
    if missing:
        raise ValueError("Kolom wajib belum ada: " + ", ".join(sorted(missing)))

    clean = clean[list(REQUIRED_COLUMNS)].copy()
    if clean.empty:
        raise ValueError("CSV kosong.")
    if len(clean) > 25000:
        raise ValueError("Demo dibatasi maksimum 25.000 baris.")
    if clean.isna().any().any():
        raise ValueError("Ada kolom wajib yang kosong. Periksa datanya.")

    clean["product"] = clean["product"].astype(str).str.strip()
    if clean["product"].eq("").any():
        raise ValueError("Nama produk tidak boleh kosong.")
    clean["date"] = pd.to_datetime(clean["date"], format="%Y-%m-%d", errors="coerce")
    if clean["date"].isna().any():
        raise ValueError("Tanggal wajib berformat YYYY-MM-DD, misalnya 2026-11-30.")

    clean["units_sold"] = pd.to_numeric(clean["units_sold"], errors="coerce")
    numeric = clean["units_sold"].to_numpy(dtype=float)
    if not np.isfinite(numeric).all() or (numeric < 0).any():
        raise ValueError("units_sold harus angka nonnegatif yang valid.")
    if (numeric != np.floor(numeric)).any():
        raise ValueError("units_sold harus bilangan bulat (jumlah unit).")
    clean["units_sold"] = clean["units_sold"].astype(int)
    if clean.duplicated(subset=["date", "product"]).any():
        raise ValueError("Ada tanggal ganda untuk produk yang sama.")

    clean = clean.sort_values(["product", "date"]).reset_index(drop=True)
    for product, group in clean.groupby("product"):
        expected = pd.date_range(group["date"].min(), group["date"].max(), freq="D")
        if len(group) != len(expected):
            raise ValueError(
                f"Produk '{product}' memiliki tanggal yang hilang. "
                "Lengkapi tanggal; isi 0 hanya jika benar-benar tidak ada penjualan."
            )
        if len(group) < MIN_DAYS:
            raise ValueError(
                f"Produk '{product}' hanya memiliki {len(group)} hari; "
                f"minimal {MIN_DAYS} hari data berurutan diperlukan."
            )
    return clean


def features_from_history(history: Sequence[float], date: pd.Timestamp) -> dict:
    """Build features using ONLY observations strictly before the target date."""
    if len(history) < MIN_HISTORY:
        raise ValueError(f"Perlu minimal {MIN_HISTORY} hari data historis.")
    values = np.asarray(history, dtype=float)
    day = pd.Timestamp(date)
    return {
        "lag_1": float(values[-1]),
        "lag_7": float(values[-7]),
        "lag_14": float(values[-14]),
        "mean_7": float(values[-7:].mean()),
        "mean_14": float(values[-14:].mean()),
        "std_7": float(values[-7:].std(ddof=0)),
        "day_of_week": int(day.dayofweek),
        "day_of_month": int(day.day),
        "month": int(day.month),
        "is_weekend": int(day.dayofweek >= 5),
    }


def make_supervised(product_data: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Convert a single product's ordered history into regression samples."""
    product_data = product_data.sort_values("date").reset_index(drop=True)
    history = product_data["units_sold"].tolist()
    days = product_data["date"].tolist()
    if len(history) < MIN_HISTORY + 1:
        raise ValueError("Data historis belum cukup untuk training.")
    features, targets = [], []
    for i in range(MIN_HISTORY, len(history)):
        features.append(features_from_history(history[:i], days[i]))
        targets.append(history[i])
    return pd.DataFrame(features, columns=list(FEATURE_COLUMNS)), np.asarray(targets)


def train_model(product_data: pd.DataFrame) -> RandomForestRegressor:
    x, y = make_supervised(product_data)
    model = RandomForestRegressor(
        n_estimators=90,
        max_depth=9,
        min_samples_leaf=3,
        n_jobs=-1,
        random_state=42,
    )
    model.fit(x, y)
    return model


def recursive_forecast(
    model: RandomForestRegressor,
    past_sales: Sequence[float],
    last_date: pd.Timestamp,
    days: int,
) -> pd.DataFrame:
    """Forecast sequentially, feeding predictions back into later lags."""
    if not (1 <= days <= 60):
        raise ValueError("Horizon harus antara 1 dan 60 hari.")
    running_history = [float(val) for val in past_sales]
    output = []
    for step in range(1, days + 1):
        date = pd.Timestamp(last_date) + pd.Timedelta(days=step)
        x = pd.DataFrame([features_from_history(running_history, date)])
        predicted = max(0.0, float(model.predict(x[list(FEATURE_COLUMNS)])[0]))
        running_history.append(predicted)
        output.append({"date": date, "predicted_units": predicted})
    return pd.DataFrame(output)


def reorder_quantity(forecast_units: float, current_stock: int, safety_buffer: int) -> int:
    """Illustrative restock estimate (no inbound stock or lead-time uncertainty)."""
    if not isfinite(float(forecast_units)) or forecast_units < 0:
        raise ValueError("Prediksi permintaan harus nonnegatif.")
    if current_stock < 0 or safety_buffer < 0:
        raise ValueError("Stok dan buffer tidak boleh negatif.")
    return max(0, ceil(float(forecast_units) + safety_buffer - current_stock))


def evaluate_and_forecast(product_data: pd.DataFrame, horizon: int = 7) -> dict:
    """Rolling-origin backtests followed by a future forecast.

    Each of up to three disjoint 28-day test blocks is predicted recursively.
    Only rows before each block can be used for model training or as lags.
    Shorter series (>= 120 days) use as many folds as data supports.
    """
    if not (1 <= horizon <= 30):
        raise ValueError("Pilih horizon 1 hingga 30 hari.")

    ordered = product_data.sort_values("date").reset_index(drop=True)
    if len(ordered) < MIN_DAYS:
        raise ValueError(f"Minimal {MIN_DAYS} hari data diperlukan.")
    if ordered["date"].duplicated().any():
        raise ValueError("Tanggal produk tidak boleh ganda.")
    if len(pd.date_range(ordered["date"].min(), ordered["date"].max())) != len(ordered):
        raise ValueError("Data memiliki tanggal yang hilang.")
    if not np.isfinite(ordered["units_sold"].to_numpy(dtype=float)).all():
        raise ValueError("Penjualan harus berupa angka valid.")

    folds_count = min(
        MAX_BACKTEST_FOLDS,
        (len(ordered) - MIN_INITIAL_TRAIN) // HOLDOUT_DAYS,
    )
    if folds_count < 1:
        raise ValueError("Data tidak cukup untuk rolling backtesting.")

    validation_parts = []
    fold_summaries = []
    for fold_idx in range(folds_count):
        test_start_index = len(ordered) - (folds_count - fold_idx) * HOLDOUT_DAYS
        test_end_index = test_start_index + HOLDOUT_DAYS
        train = ordered.iloc[:test_start_index]
        test = ordered.iloc[test_start_index:test_end_index]

        model = train_model(train)
        result = recursive_forecast(
            model,
            train["units_sold"].tolist(),
            train["date"].iloc[-1],
            HOLDOUT_DAYS,
        )
        actual = test["units_sold"].to_numpy(dtype=float)
        predicted = result["predicted_units"].to_numpy(dtype=float)
        baseline = np.full(HOLDOUT_DAYS, float(train["units_sold"].tail(7).mean()))
        weekly = np.resize(train["units_sold"].tail(7).to_numpy(dtype=float), HOLDOUT_DAYS)

        validation_parts.append(pd.DataFrame({
            "fold": fold_idx + 1,
            "date": test["date"].to_numpy(),
            "actual": actual,
            "model_prediction": predicted,
            "baseline_prediction": baseline,
            "weekly_prediction": weekly,
        }))
        fold_summaries.append({
            "fold": fold_idx + 1,
            "train_until": train["date"].iloc[-1],
            "test_start": test["date"].iloc[0],
            "test_end": test["date"].iloc[-1],
            "mae_random_forest": float(mean_absolute_error(actual, predicted)),
            "mae_avg7": float(mean_absolute_error(actual, baseline)),
            "mae_weekly": float(mean_absolute_error(actual, weekly)),
        })

    validation = pd.concat(validation_parts, ignore_index=True)
    folds = pd.DataFrame(fold_summaries)
    actual = validation["actual"].to_numpy(dtype=float)
    predicted = validation["model_prediction"].to_numpy(dtype=float)
    errors = np.abs(actual - predicted)
    total_actual = actual.sum()
    wape = float(errors.sum() / total_actual * 100) if total_actual > 0 else None

    # Retrain using the entire observed history only for the future forecast.
    full_model = train_model(ordered)
    future = recursive_forecast(
        full_model,
        ordered["units_sold"].tolist(),
        ordered["date"].iloc[-1],
        horizon,
    )
    importance = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "importance": full_model.feature_importances_.astype(float),
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    metrics = {
        "Random Forest": float(mean_absolute_error(actual, predicted)),
        "Rata-rata 7 hari": float(mean_absolute_error(actual, validation["baseline_prediction"])),
        "Pola minggu lalu": float(mean_absolute_error(actual, validation["weekly_prediction"])),
    }
    return {
        "validation": validation,
        "folds": folds,
        "fold_count": folds_count,
        "future": future,
        "model_mae": metrics["Random Forest"],
        "baseline_mae": metrics["Rata-rata 7 hari"],
        "weekly_mae": metrics["Pola minggu lalu"],
        "best_method": min(metrics, key=metrics.get),
        "wape": wape,
        "importance": importance,
        "total_forecast": float(future["predicted_units"].sum()),
        "history_end": ordered["date"].iloc[-1],
        "train_end": folds["train_until"].iloc[-1],
    }
