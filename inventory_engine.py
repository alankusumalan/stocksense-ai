"""StockSense AI 3.0 — transparent, deterministic inventory planning.

Input forecasts and rolling-origin prediction errors come from forecast_engine.
All prices, sales and stocks in the demo are illustrative. No LLM required.

Simplifying assumptions:
- A continuous-review reorder threshold is used with an order-up-to target.
- Existing purchase orders are counted in inventory position, even though
  their exact arrival dates are unknown.
- A normal approximation is used for a chosen cycle-service level, with
  independent daily forecast errors and demand/lead-time variability.
- Daily forecast residuals are proxies for uncertainty and not calibrated
  guarantees for a lead-time service level.
"""

from __future__ import annotations

from math import ceil, isfinite, sqrt
from statistics import NormalDist

import numpy as np
import pandas as pd

SERVICE_LEVELS = (90, 95, 98, 99)


def _nonnegative_integer(value: int, label: str) -> int:
    """Reject decimals, negative counts and booleans for stock units/days."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{label} harus bilangan bulat.")
    if int(value) < 0:
        raise ValueError(f"{label} tidak boleh negatif.")
    return int(value)


def calculate_inventory_plan(
    forecast: pd.DataFrame,
    validation: pd.DataFrame,
    *,
    on_hand: int,
    on_order: int,
    backorders: int,
    lead_time_days: int,
    review_days: int,
    service_level: int,
    lead_time_std_days: float = 0.0,
) -> dict:
    """Return a reorder point and illustrative order quantity.

    lead_time_days: expected supplier delay in days
    review_days: additional demand coverage after expected delivery
    service_level: target cycle service level, as percentage
    lead_time_std_days: assumed standard deviation of supplier delay (days)
    """
    on_hand = _nonnegative_integer(on_hand, "Stok tersedia")
    on_order = _nonnegative_integer(on_order, "Stok dalam pemesanan")
    backorders = _nonnegative_integer(backorders, "Backorder")
    lead_time_days = _nonnegative_integer(lead_time_days, "Lead time")
    review_days = _nonnegative_integer(review_days, "Cakupan tambahan")

    if not 1 <= lead_time_days <= 30:
        raise ValueError("Lead time harus antara 1 dan 30 hari.")
    if not 1 <= review_days <= 14:
        raise ValueError("Cakupan tambahan harus antara 1 dan 14 hari.")
    if isinstance(service_level, (bool, np.bool_)) or service_level not in SERVICE_LEVELS:
        raise ValueError("Service level harus 90, 95, 98, atau 99 persen.")
    try:
        lead_time_std_days = float(lead_time_std_days)
    except (TypeError, ValueError) as exc:
        raise ValueError("Variasi lead time harus berupa angka.") from exc
    if not isfinite(lead_time_std_days) or not 0 <= lead_time_std_days <= 14:
        raise ValueError("Variasi lead time harus antara 0 dan 14 hari.")

    if not isinstance(forecast, pd.DataFrame) or not {"date", "predicted_units"}.issubset(forecast.columns):
        raise ValueError("Forecast tidak memiliki kolom date dan predicted_units.")
    if not isinstance(validation, pd.DataFrame) or not {"actual", "model_prediction"}.issubset(validation.columns):
        raise ValueError("Data backtest tidak lengkap.")

    coverage_days = lead_time_days + review_days
    if len(forecast) < coverage_days:
        raise ValueError("Forecast belum mencakup seluruh lead time dan periode tambahan.")
    if len(validation) < 2:
        raise ValueError("Perlu minimal 2 observasi backtest untuk mengukur ketidakpastian.")

    predictions = pd.to_numeric(forecast["predicted_units"], errors="coerce").to_numpy(dtype=float)
    actual = pd.to_numeric(validation["actual"], errors="coerce").to_numpy(dtype=float)
    fitted = pd.to_numeric(validation["model_prediction"], errors="coerce").to_numpy(dtype=float)
    if not (np.isfinite(predictions).all() and np.isfinite(actual).all() and np.isfinite(fitted).all()):
        raise ValueError("Forecast atau backtest memiliki angka tidak valid.")
    if (predictions < 0).any() or (actual < 0).any() or (fitted < 0).any():
        raise ValueError("Jumlah unit tidak boleh negatif.")

    dates = pd.to_datetime(forecast["date"], errors="coerce")
    if dates.isna().any() or dates.duplicated().any():
        raise ValueError("Tanggal forecast tidak valid atau ganda.")
    if not dates.is_monotonic_increasing or not (dates.diff().dropna() == pd.Timedelta(days=1)).all():
        raise ValueError("Tanggal forecast harus berurutan tanpa jeda.")

    # Estimates of demand over the two relevant windows.
    demand_during_lead = float(predictions[:lead_time_days].sum())
    demand_over_cover = float(predictions[:coverage_days].sum())
    average_daily_demand = demand_during_lead / lead_time_days

    # Rolling-backtest residuals: actual minus predicted. Sample std (ddof=1).
    residual = actual - fitted
    daily_error_std = float(np.std(residual, ddof=1))
    daily_bias = float(residual.mean())
    z = float(NormalDist().inv_cdf(int(service_level) / 100.0))

    # Approximation for independent daily error and uncertain supplier lead time.
    lead_variance = lead_time_days * daily_error_std ** 2 + (average_daily_demand * lead_time_std_days) ** 2
    cover_variance = coverage_days * daily_error_std ** 2 + (average_daily_demand * lead_time_std_days) ** 2
    lead_safety = int(ceil(z * sqrt(lead_variance)))
    cover_safety = int(ceil(z * sqrt(cover_variance)))

    reorder_point = int(ceil(demand_during_lead + lead_safety))
    order_up_to = int(ceil(demand_over_cover + cover_safety))
    inventory_position = on_hand + on_order - backorders
    should_reorder = inventory_position <= reorder_point and order_up_to > inventory_position
    recommended_order = max(0, order_up_to - inventory_position) if should_reorder else 0

    return {
        "expected_lead_demand": round(demand_during_lead, 2),
        "expected_coverage_demand": round(demand_over_cover, 2),
        "average_daily_demand": round(average_daily_demand, 2),
        "error_std_daily": round(daily_error_std, 3),
        "error_bias_daily": round(daily_bias, 3),
        "z_score": round(z, 3),
        "safety_stock": lead_safety,
        "target_safety_stock": cover_safety,
        "reorder_point": reorder_point,
        "order_up_to": order_up_to,
        "inventory_position": inventory_position,
        "should_reorder": bool(should_reorder),
        "recommended_order": int(recommended_order),
        "lead_time_days": lead_time_days,
        "review_days": review_days,
        "service_level": int(service_level),
        "lead_time_std_days": lead_time_std_days,
        "cover_days": coverage_days,
    }
