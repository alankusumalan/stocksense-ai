"""StockSense AI 6.0: transparent, illustrative inventory what-if scenarios.

No profit optimization, real prices, stockout probability, or purchasing automation.
All costs are user-entered assumptions, not verified commercial values.
"""

from __future__ import annotations

from math import isfinite

import pandas as pd

from inventory_engine import SERVICE_LEVELS, calculate_inventory_plan


def _nonnegative_money(value: int | float, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} harus angka nonnegatif.")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} harus angka nonnegatif.") from exc
    if not isfinite(parsed) or parsed < 0 or parsed > 1_000_000_000_000:
        raise ValueError(f"{label} harus angka nonnegatif yang wajar.")
    return parsed


def compare_scenarios(
    forecast: pd.DataFrame,
    validation: pd.DataFrame,
    *,
    on_hand: int,
    on_order: int,
    backorders: int,
    lead_time_days: int,
    review_days: int,
    lead_time_std_days: float,
    unit_purchase_cost: float,
    unit_holding_cost_month: float,
    purchasing_budget: float,
) -> list[dict]:
    """Compare all available cycle service-level settings on the SAME forecast.

    Holding-cost proxy = target safety stock × cost per unit per month.
    The proxy is NOT total realized inventory cost or a true cost optimum.
    """
    price = _nonnegative_money(unit_purchase_cost, "Harga beli per unit")
    holding = _nonnegative_money(unit_holding_cost_month, "Biaya simpan bulanan")
    budget = _nonnegative_money(purchasing_budget, "Budget pemesanan")
    results = []
    for service_level in SERVICE_LEVELS:
        plan = calculate_inventory_plan(
            forecast,
            validation,
            on_hand=on_hand,
            on_order=on_order,
            backorders=backorders,
            lead_time_days=lead_time_days,
            review_days=review_days,
            service_level=service_level,
            lead_time_std_days=lead_time_std_days,
        )
        purchase_capital = round(plan["recommended_order"] * price, 2)
        holding_proxy = round(plan["target_safety_stock"] * holding, 2)
        results.append({
            "Service level (%)": int(service_level),
            "Safety stock (unit)": int(plan["safety_stock"]),
            "Reorder point (unit)": int(plan["reorder_point"]),
            "Target stok (unit)": int(plan["order_up_to"]),
            "Usulan order (unit)": int(plan["recommended_order"]),
            "Modal pemesanan (Rp)": purchase_capital,
            "Proksi biaya simpan/bulan (Rp)": holding_proxy,
            "Dalam budget": bool(purchase_capital <= budget),
            "Status": "Perlu restock" if plan["should_reorder"] else "Cukup",
        })
    return results


def scenario_table(records: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(records)
