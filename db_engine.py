"""SQLite persistence for *synthetic demo* inventory analysis snapshots.

Never write user-uploaded sales records to this shared demo database.
This is a local teaching aid, not a multi-user production backend.
"""

from __future__ import annotations

import json
from contextlib import closing
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DB_VERSION = 1
MAX_ROWS = 500
VALID_HASH = re.compile(r"^[0-9a-f]{64}$")


def _connect(db_path: str | Path) -> sqlite3.Connection:
    connection = sqlite3.connect(str(db_path), timeout=15.0)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA busy_timeout=15000")
    return connection


def init_db(db_path: str | Path) -> None:
    """Create a local SQLite database and table (safe to call repeatedly)."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(_connect(path)) as connection, connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS inventory_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                product TEXT NOT NULL,
                data_hash TEXT NOT NULL,
                history_end TEXT NOT NULL,
                settings_json TEXT NOT NULL,
                metrics_json TEXT NOT NULL,
                plan_json TEXT NOT NULL
            )
            """
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_inventory_runs_product_id "
            "ON inventory_runs(product, id)"
        )


def _validated_payload(run: dict[str, Any]) -> tuple[str, str, str, str, str, str]:
    if not isinstance(run, dict):
        raise ValueError("Rekaman analisis harus berupa dictionary.")
    if run.get("source") != "Data demo":
        raise ValueError("Hanya hasil dari Data demo yang boleh disimpan di SQLite bersama.")

    product = run.get("product")
    if not isinstance(product, str) or not product.strip() or len(product) > 120:
        raise ValueError("Nama produk harus berupa teks 1-120 karakter.")
    digest = run.get("data_hash")
    if not isinstance(digest, str) or not VALID_HASH.fullmatch(digest):
        raise ValueError("Fingerprint data tidak valid.")
    history_end = run.get("history_end")
    try:
        if not isinstance(history_end, str):
            raise ValueError
        datetime.strptime(history_end, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError("Tanggal terakhir data harus YYYY-MM-DD.") from exc

    fields = []
    for name in ("settings", "metrics", "plan"):
        data = run.get(name)
        if not isinstance(data, dict) or not data:
            raise ValueError(f"Bagian {name} harus berupa dictionary dan tidak kosong.")
        try:
            serialized = json.dumps(data, ensure_ascii=False, allow_nan=False)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f"Bagian {name} memiliki nilai yang tidak dapat disimpan dalam JSON.") from exc
        if len(serialized) > 20000:
            raise ValueError(f"Bagian {name} terlalu besar untuk contoh database.")
        fields.append(serialized)

    for required in ("reorder_point", "inventory_position", "recommended_order", "should_reorder"):
        if required not in run["plan"]:
            raise ValueError(f"Bagian plan belum memuat {required}.")
    for required in ("model_mae", "baseline_mae", "weekly_mae", "fold_count", "best_method"):
        if required not in run["metrics"]:
            raise ValueError(f"Bagian metrics belum memuat {required}.")

    return product.strip(), digest, history_end, fields[0], fields[1], fields[2]


def save_run(db_path: str | Path, run: dict[str, Any]) -> int:
    """Insert a demo-only inventory decision, returning its SQLite row ID."""
    product, digest, history_end, settings, metrics, plan = _validated_payload(run)
    init_db(db_path)
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with closing(_connect(db_path)) as connection, connection:
        cursor = connection.execute(
            """INSERT INTO inventory_runs
                (created_at, product, data_hash, history_end,
                 settings_json, metrics_json, plan_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (created_at, product, digest, history_end, settings, metrics, plan),
        )
        return int(cursor.lastrowid)


def list_runs(db_path: str | Path, limit: int = MAX_ROWS) -> list[dict]:
    """Return recent synthetic demo snapshots, newest first."""
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_ROWS:
        raise ValueError(f"Limit harus bilangan bulat 1-{MAX_ROWS}.")
    init_db(db_path)
    with closing(_connect(db_path)) as connection:
        rows = connection.execute(
            """SELECT id, created_at, product, data_hash, history_end,
                      settings_json, metrics_json, plan_json
               FROM inventory_runs ORDER BY id DESC LIMIT ?""",
            (limit,),
        ).fetchall()
    return [
        {
            "id": int(row["id"]),
            "created_at": row["created_at"],
            "product": row["product"],
            "data_hash": row["data_hash"],
            "history_end": row["history_end"],
            "settings": json.loads(row["settings_json"]),
            "metrics": json.loads(row["metrics_json"]),
            "plan": json.loads(row["plan_json"]),
        }
        for row in rows
    ]


def latest_by_product(runs: list[dict], data_hash: str | None = None) -> list[dict]:
    """Take only newest run per product, optionally for the same dataset."""
    latest: dict[str, dict] = {}
    for item in sorted(runs, key=lambda r: int(r["id"]), reverse=True):
        if data_hash is not None and item["data_hash"] != data_hash:
            continue
        latest.setdefault(item["product"], item)
    return sorted(latest.values(), key=lambda r: r["product"])


def dashboard_rows(runs: list[dict]) -> list[dict]:
    """Turn last saved plans into easy-to-display dashboard records."""
    records = []
    for run in runs:
        plan = run["plan"]
        metrics = run["metrics"]
        records.append({
            "Produk": run["product"],
            "Tanggal simpan (UTC)": run["created_at"],
            "Akhir data": run["history_end"],
            "Stok tersedia": int(run["settings"].get("on_hand", 0)),
            "Inventory position": int(plan["inventory_position"]),
            "Safety stock": int(plan.get("safety_stock", 0)),
            "Reorder point": int(plan["reorder_point"]),
            "Usulan order": int(plan["recommended_order"]),
            "Status": "Perlu restock" if plan["should_reorder"] else "Cukup",
            "MAE Random Forest": round(float(metrics["model_mae"]), 2),
        })
    return records
