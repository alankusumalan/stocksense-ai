"""StockSense AI 5.0 — forecasting, inventory, SQLite and offline monitoring."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from io import BytesIO
from pathlib import Path
from datetime import date

import pandas as pd
import streamlit as st

from forecast_engine import evaluate_and_forecast, prepare_sales_data
from inventory_engine import calculate_inventory_plan
from db_engine import dashboard_rows, init_db, latest_by_product, list_runs, save_run
from monitoring_engine import assess_product_monitoring, monitoring_table

APP_VERSION = "5.0"
BASE_DIR = Path(__file__).resolve().parent
SAMPLE_CSV = BASE_DIR / "sample_data" / "sales_history.csv"
DB_FILE = BASE_DIR / "runtime" / "stocksense_demo.db"
SESSION_KEY = "stock_v50_result"
MONITOR_SESSION_KEY = "stock_v50_monitoring"
REQUIRED_RESULT_KEYS = {
    "fold_count", "folds", "weekly_mae", "best_method", "importance",
    "model_mae", "baseline_mae", "wape", "validation", "future",
    "total_forecast", "history_end",
}

st.set_page_config(
    page_title="StockSense AI | Forecasting & Inventory",
    page_icon="📦",
    layout="wide",
)

st.title("📦 StockSense AI")
st.caption("Demand Forecasting • Inventory Dashboard • SQLite Demo • Monitoring | Versi 5.0")
st.write(
    "Prediksi penjualan dengan **Random Forest** dan simulasikan keputusan stok "
    "menggunakan **safety stock**, **reorder point**, dan **supplier lead time**. "
    "Versi 5.0 menambahkan pemeriksaan kualitas prediksi, kesegaran data, dan CI otomatis."
)
st.info(
    "🧪 Ini proyek portofolio. Data demo bersifat **fiktif**, bukan stok atau "
    "perkiraan penjualan real-time. Keputusan pemesanan tetap perlu diperiksa manusia."
)

with st.sidebar:
    page = st.radio("Halaman", ["📈 Analisis Produk", "📊 Inventory Dashboard", "🗄️ Riwayat SQLite", "🧪 Model Monitoring"])
    st.divider()
    st.header("⚙️ Sumber Data")
    source = st.radio("Pilih data", ["Data demo", "Upload CSV saya"])
    uploaded = None
    if source == "Upload CSV saya":
        uploaded = st.file_uploader(
            "Unggah CSV penjualan", type=["csv"],
            help="Kolom: date, product, units_sold. Minimal 120 tanggal berurutan per produk.",
        )
    st.divider()
    st.caption("Python • Pandas • scikit-learn • Streamlit")
    st.caption("Tidak memerlukan API key atau layanan AI eksternal.")

if source == "Upload CSV saya" and uploaded is None:
    st.warning("Unggah file CSV atau gunakan Data demo.")
    st.stop()

try:
    raw = pd.read_csv(BytesIO(uploaded.getvalue())) if uploaded is not None else pd.read_csv(SAMPLE_CSV)
    data = prepare_sales_data(raw)
except (ValueError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
    st.error(f"Data CSV tidak valid: {exc}")
    st.stop()

with st.expander("📄 Format CSV dan aturan data"):
    st.code("date,product,units_sold\n2026-11-28,Botol Minum Outdoor,20\n2026-11-29,Botol Minum Outdoor,25")
    st.write(
        "Satu baris per tanggal dan produk. `units_sold` harus bilangan bulat "
        "nonnegatif. Tidak boleh ada tanggal yang hilang. Bila tidak ada penjualan, "
        "isi 0 hanya jika kondisi itu memang benar."
    )
    st.download_button(
        "⬇️ Download contoh dataset", SAMPLE_CSV.read_bytes(),
        file_name="stocksense_sample_sales.csv", mime="text/csv",
    )

products = sorted(data["product"].unique().tolist())
data_hash = hashlib.sha256(data.to_csv(index=False).encode("utf-8")).hexdigest()

# SQLite di sini hanya untuk snapshot data demo (bukan data unggahan pelanggan).
# Di Streamlit Community Cloud, filesystem lokal TIDAK permanen setelah restart.
try:
    init_db(DB_FILE)
except (OSError, sqlite3.Error) as exc:
    st.error(f"SQLite lokal tidak bisa dibuka: {type(exc).__name__}. Periksa izin folder runtime.")
    st.stop()


def demo_snapshot(product_name: str, settings: dict, analysis: dict, plan: dict, last_date: str) -> dict:
    """Ringkas hasil ML menjadi JSON tanpa menyimpan data penjualan mentah."""
    return {
        "source": "Data demo",
        "product": product_name,
        "data_hash": data_hash,
        "history_end": last_date,
        "settings": settings,
        "metrics": {
            "model_mae": round(float(analysis["model_mae"]), 4),
            "baseline_mae": round(float(analysis["baseline_mae"]), 4),
            "weekly_mae": round(float(analysis["weekly_mae"]), 4),
            "wape": None if analysis["wape"] is None else round(float(analysis["wape"]), 3),
            "fold_count": int(analysis["fold_count"]),
            "best_method": str(analysis["best_method"]),
            "total_forecast": round(float(analysis["total_forecast"]), 3),
        },
        "plan": plan,
    }


if page == "📊 Inventory Dashboard":
    st.subheader("📊 Multi-Product Inventory Dashboard")
    st.write(
        "Ringkasan **hasil analisis yang sudah disimpan**, bukan stok real-time. "
        "Setiap produk mengambil hasil simpan terbaru untuk dataset demo ini."
    )
    st.warning(
        "Database SQLite ini **dibagikan ke semua pengunjung aplikasi demo** dan file dapat "
        "hilang saat Streamlit Cloud restart/redeploy. Simpan hanya data fiktif. "
        "Unduh CSV untuk backup."
    )
    if source != "Data demo":
        st.info("Dashboard bersama hanya menggunakan Data demo. Pilih 'Data demo' di sidebar.")
        st.stop()

    with st.expander("🧪 Isi dashboard dengan analisis seluruh produk demo", expanded=False):
        st.write(
            "Tombol ini melatih model masing-masing produk dari dataset fiktif, lalu "
            "menyimpan satu snapshot per produk. Stok awal yang dipakai hanya contoh."
        )
        demo_inventory = {
            "Botol Minum Outdoor": 80,
            "Tas Daypack 20L": 40,
            "Jaket Hujan": 60,
        }
        st.caption("Pengaturan: lead time 7 hari; cakupan 7 hari; service level 95%; variasi lead time 1 hari.")
        if st.button("🚀 Analisis & simpan semua produk demo", type="primary"):
            progress = st.progress(0)
            try:
                for idx, name in enumerate(products, start=1):
                    group = data.loc[data["product"] == name].sort_values("date")
                    analysis = evaluate_and_forecast(group, horizon=14)
                    if REQUIRED_RESULT_KEYS.difference(analysis):
                        raise ValueError("Versi forecast_engine.py belum cocok dengan UI 4.0.")
                    initial_stock = demo_inventory.get(name, 50)
                    plan = calculate_inventory_plan(
                        analysis["future"], analysis["validation"],
                        on_hand=initial_stock, on_order=0, backorders=0,
                        lead_time_days=7, review_days=7,
                        service_level=95, lead_time_std_days=1.0,
                    )
                    settings = {
                        "on_hand": initial_stock, "on_order": 0, "backorders": 0,
                        "lead_time": 7, "review_days": 7,
                        "service_level": 95, "lead_time_std": 1.0,
                    }
                    save_run(DB_FILE, demo_snapshot(
                        name, settings, analysis, plan, str(group["date"].iloc[-1].date())
                    ))
                    progress.progress(idx / len(products))
                st.success("Selesai. Snapshot semua produk demo telah disimpan ke SQLite lokal.")
            except (ValueError, KeyError, OSError, sqlite3.Error) as exc:
                st.error(f"Proses batch gagal: {exc}")

    records = latest_by_product(list_runs(DB_FILE), data_hash=data_hash)
    if not records:
        st.info("Belum ada snapshot. Klik 'Analisis & simpan semua produk demo' atau simpan satu produk di halaman Analisis Produk.")
        st.stop()
    summary = pd.DataFrame(dashboard_rows(records))
    total_order = int(summary["Usulan order"].sum())
    to_reorder = int((summary["Status"] == "Perlu restock").sum())
    col1, col2, col3 = st.columns(3)
    col1.metric("Produk dianalisis", len(records))
    col2.metric("Perlu restock", to_reorder)
    col3.metric("Total usulan order", f"{total_order:,} unit")
    st.dataframe(summary, hide_index=True, use_container_width=True)
    st.bar_chart(summary.set_index("Produk")[["Usulan order", "Reorder point"]])
    st.download_button(
        "⬇️ Download Dashboard CSV",
        data=summary.to_csv(index=False).encode("utf-8-sig"),
        file_name="stocksense_dashboard_v40.csv", mime="text/csv",
    )
    st.caption("Jumlah order adalah simulasi dari analisis terakhir; tidak ada pembelian otomatis.")
    st.stop()

if page == "🧪 Model Monitoring":
    st.subheader("🧪 Model Monitoring & Evaluation — Versi 5.0")
    st.write(
        "Ini **evaluasi offline** dari dataset dan rolling backtest, bukan monitoring "
        "prediksi real-time. Perubahan rata-rata penjualan 28 hari adalah indikator "
        "sederhana, bukan bukti *model drift*."
    )
    st.warning(
        "Dataset demo berakhir 30 November 2026; peringatan kesegaran data "
        "berdasarkan tanggal sekarang adalah perilaku yang diharapkan. "
        "Tidak ada data pribadi yang disimpan di dashboard ini."
    )
    if source != "Data demo":
        st.info("Monitoring batch Versi 5.0 hanya untuk Data demo. Pilih 'Data demo' di sidebar.")
        st.stop()

    with st.form("monitoring_controls"):
        c1, c2, c3 = st.columns(3)
        with c1:
            stale_days = st.number_input("Peringatan jika data lebih tua dari (hari)", 1, 3650, 30)
        with c2:
            wape_threshold = st.number_input("Batas WAPE backtest (%)", 0.0, 500.0, 30.0, 5.0)
        with c3:
            shift_threshold = st.number_input("Batas perubahan rata-rata 28 hari (%)", 0.0, 500.0, 35.0, 5.0)
        run_monitoring = st.form_submit_button("🧪 Jalankan Evaluasi 3 Produk Demo", type="primary")

    monitoring_selection = {
        "hash": data_hash,
        "evaluated_on": date.today().isoformat(),
        "stale_days": int(stale_days),
        "wape_threshold": float(wape_threshold),
        "shift_threshold": float(shift_threshold),
    }
    if run_monitoring:
        try:
            report_rows = []
            progress = st.progress(0)
            with st.spinner("Melatih dan mengevaluasi semua produk demo..."):
                for i, name in enumerate(products, start=1):
                    group = data.loc[data["product"] == name].sort_values("date").copy()
                    analysis = evaluate_and_forecast(group, horizon=14)
                    if REQUIRED_RESULT_KEYS.difference(analysis):
                        raise ValueError("Format forecast_engine.py belum cocok dengan aplikasi 5.0.")
                    report_rows.append(assess_product_monitoring(
                        group, analysis,
                        stale_after_days=int(stale_days),
                        max_wape_pct=float(wape_threshold),
                        demand_shift_pct=float(shift_threshold),
                    ))
                    progress.progress(i / len(products))
            st.session_state[MONITOR_SESSION_KEY] = {
                "selection": monitoring_selection,
                "records": report_rows,
            }
            st.success("Evaluasi offline selesai.")
        except (ValueError, KeyError, TypeError, OSError) as exc:
            st.session_state.pop(MONITOR_SESSION_KEY, None)
            st.error(f"Evaluasi gagal: {exc}")

    saved_monitor = st.session_state.get(MONITOR_SESSION_KEY)
    if not saved_monitor or saved_monitor.get("selection") != monitoring_selection:
        st.info("Klik **Jalankan Evaluasi 3 Produk Demo** untuk menampilkan laporan pada ambang yang dipilih.")
        st.stop()

    records = saved_monitor["records"]
    warning_count = sum(bool(r["alerts"]) for r in records)
    rf_best = sum(r["mae_random_forest"] <= r["best_baseline_mae"] for r in records)
    m1, m2, m3 = st.columns(3)
    m1.metric("Produk dievaluasi", len(records))
    m2.metric("Produk perlu ditinjau", warning_count)
    m3.metric("RF unggul / setara baseline", f"{rf_best}/{len(records)}")

    table = monitoring_table(records)
    st.dataframe(table, hide_index=True, use_container_width=True)
    st.write("**Perbandingan MAE menurut produk**")
    st.bar_chart(table.set_index("Produk")[["MAE RF", "MAE Baseline Terbaik"]])
    for record in records:
        with st.expander(f"{record['product']} — {record['status']}"):
            st.write(
                f"Backtest: {record['fold_count']} fold; "
                f"MAE RF {record['mae_random_forest']:.2f}; "
                f"WAPE {record['wape_pct'] if record['wape_pct'] is not None else 'N/A'}%."
            )
            if record["alerts"]:
                for alert in record["alerts"]:
                    st.warning(alert)
            else:
                st.success("Tidak ada ambang demo terlampaui. Ini bukan jaminan kinerja produksi.")

    st.download_button(
        "⬇️ Download Monitoring CSV",
        data=table.to_csv(index=False).encode("utf-8-sig"),
        file_name="stocksense_monitoring_v50.csv", mime="text/csv",
    )
    st.download_button(
        "⬇️ Download Monitoring JSON",
        data=json.dumps(records, indent=2, ensure_ascii=False, allow_nan=False),
        file_name="stocksense_monitoring_v50.json", mime="application/json",
    )
    st.caption(
        "Monitoring ini tidak terhubung ke transaksi nyata atau scheduler. "
        "GitHub Actions menjalankan evaluasi secara otomatis ketika kode berubah."
    )
    st.stop()


if page == "🗄️ Riwayat SQLite":
    st.subheader("🗄️ Riwayat Analisis — SQLite Lokal")
    st.warning(
        "Data di halaman ini adalah **snapshot data demo yang dapat dilihat pengunjung lain**. "
        "SQLite lokal bukan penyimpanan permanen pada Streamlit Community Cloud."
    )
    records = list_runs(DB_FILE)
    st.metric("Snapshot tersimpan", len(records))
    if not records:
        st.info("Belum ada riwayat. Jalankan analisis Data demo dan simpan hasilnya terlebih dahulu.")
        st.stop()
    rows = dashboard_rows(records)
    history = pd.DataFrame(rows)
    history.insert(0, "ID", [item["id"] for item in records])
    st.dataframe(history, use_container_width=True, hide_index=True)
    st.download_button(
        "⬇️ Download Riwayat CSV",
        data=history.to_csv(index=False).encode("utf-8-sig"),
        file_name="stocksense_history_v40.csv", mime="text/csv",
    )
    st.download_button(
        "⬇️ Backup Riwayat JSON",
        data=json.dumps(records, indent=2, ensure_ascii=False, allow_nan=False),
        file_name="stocksense_history_v40.json", mime="application/json",
    )
    st.caption("Maksimum 500 rekaman terakhir ditampilkan. Data CSV unggahan tidak disimpan ke SQLite.")
    st.stop()


st.subheader("1. Atur prediksi dan inventaris")
with st.form("forecast_form"):
    c1, c2 = st.columns(2)
    with c1:
        product = st.selectbox("Produk", products)
        lead_time = st.slider("Lead time supplier (hari)", 1, 30, 7)
        review_days = st.slider("Tambahan cakupan stok setelah barang tiba (hari)", 1, 14, 7)
        service_level = st.selectbox(
            "Target cycle service level", [90, 95, 98, 99], index=1,
            format_func=lambda x: f"{x}%",
        )
    with c2:
        on_hand = st.number_input("Stok tersedia saat ini (unit)", min_value=0, max_value=1_000_000, value=80, step=1)
        on_order = st.number_input("Stok yang sudah dipesan (unit)", min_value=0, max_value=1_000_000, value=0, step=1)
        backorders = st.number_input("Backorder belum terpenuhi (unit)", min_value=0, max_value=1_000_000, value=0, step=1)
        lead_time_std = st.number_input(
            "Estimasi variasi lead time supplier (standar deviasi, hari)",
            min_value=0.0, max_value=14.0, value=1.0, step=0.5,
            help="Isi 0 jika lead time dianggap tetap. Jika belum punya data supplier, nilai ini hanya asumsi simulasi.",
        )
    submitted = st.form_submit_button("🔍 Analisis Prediksi & Keputusan Stok", type="primary")

selection = {
    "schema_version": APP_VERSION,
    "data_hash": data_hash,
    "product": product,
    "lead_time": int(lead_time),
    "review_days": int(review_days),
    "service_level": int(service_level),
    "on_hand": int(on_hand),
    "on_order": int(on_order),
    "backorders": int(backorders),
    "lead_time_std": float(lead_time_std),
}

product_data = data.loc[data["product"] == product].sort_values("date").copy()
history_end = product_data["date"].iloc[-1]
st.caption(
    f"Data {product}: {len(product_data)} hari, "
    f"{product_data['date'].iloc[0].date()}–{history_end.date()}. "
    "Prediksi dimulai setelah tanggal terakhir dataset, bukan otomatis dari hari ini."
)

st.subheader("2. Riwayat penjualan")
st.line_chart(product_data.tail(90).set_index("date")[["units_sold"]], x_label="Tanggal", y_label="Unit terjual")

if submitted:
    try:
        with st.spinner("Melatih model, menjalankan rolling backtest, dan menghitung stok..."):
            analysis = evaluate_and_forecast(product_data, horizon=int(lead_time + review_days))
            missing_keys = REQUIRED_RESULT_KEYS.difference(analysis)
            if missing_keys:
                raise ValueError(
                    "forecast_engine.py masih versi lama. Timpa seluruh file tersebut "
                    "dengan versi 4.0. Key yang belum tersedia: " + ", ".join(sorted(missing_keys))
                )
            plan = calculate_inventory_plan(
                analysis["future"],
                analysis["validation"],
                on_hand=int(on_hand),
                on_order=int(on_order),
                backorders=int(backorders),
                lead_time_days=int(lead_time),
                review_days=int(review_days),
                service_level=int(service_level),
                lead_time_std_days=float(lead_time_std),
            )
        st.session_state[SESSION_KEY] = {
            "selection": selection, "analysis": analysis, "plan": plan,
        }
    except (ValueError, KeyError, TypeError) as exc:
        st.session_state.pop(SESSION_KEY, None)
        st.error(f"Analisis gagal: {exc}")

saved = st.session_state.get(SESSION_KEY)
if saved is None or saved.get("selection") != selection:
    st.info("Klik **Analisis Prediksi & Keputusan Stok** untuk menghitung hasil pada pengaturan ini.")
    st.stop()

result = saved.get("analysis", {})
plan = saved.get("plan", {})
if REQUIRED_RESULT_KEYS.difference(result) or not {"reorder_point", "recommended_order", "safety_stock"}.issubset(plan):
    st.session_state.pop(SESSION_KEY, None)
    st.warning("Format hasil dari sesi lama tidak cocok. Jalankan analisis ulang.")
    st.stop()

forecast = result["future"]
st.subheader("3. Demand Forecast — Random Forest")
a, b, c = st.columns(3)
a.metric("Total prediksi permintaan", f"{result['total_forecast']:.1f} unit")
b.metric("Horizon prediksi", f"{lead_time + review_days} hari")
c.metric("Akhir data historis", str(history_end.date()))
st.line_chart(forecast.set_index("date")[["predicted_units"]], x_label="Tanggal", y_label="Prediksi unit")
st.dataframe(forecast.assign(predicted_units=forecast["predicted_units"].round(1)), use_container_width=True, hide_index=True)
st.download_button(
    "⬇️ Download Forecast CSV",
    data=forecast.assign(date=forecast["date"].dt.strftime("%Y-%m-%d")).to_csv(index=False),
    file_name="stocksense_forecast_v50.csv", mime="text/csv",
)

st.subheader("4. Rolling Backtest — beberapa periode waktu")
st.write(
    f"Model diuji pada **{result['fold_count']} periode × 28 hari** tanpa "
    "menggunakan data masa depan untuk melatih model pada periode tersebut."
)
m1, m2, m3, m4 = st.columns(4)
m1.metric("MAE Random Forest", f"{result['model_mae']:.2f} unit/hari")
m2.metric("MAE Rata-rata 7 hari", f"{result['baseline_mae']:.2f} unit/hari")
m3.metric("MAE Pola Mingguan", f"{result['weekly_mae']:.2f} unit/hari")
m4.metric("WAPE Random Forest", "N/A" if result["wape"] is None else f"{result['wape']:.1f}%")
if result["best_method"] != "Random Forest":
    st.warning(
        f"Baseline terbaik pada backtest: **{result['best_method']}**. "
        "Perencanaan stok di bawah masih memakai prediksi Random Forest "
        "agar metodenya konsisten; hal ini perlu diuji lebih lanjut."
    )
else:
    st.success("Random Forest memiliki MAE terbaik pada rolling backtest ini.")

fold_table = result["folds"].copy()
for col in ("train_until", "test_start", "test_end"):
    fold_table[col] = fold_table[col].dt.strftime("%Y-%m-%d")
st.dataframe(fold_table.round(2), use_container_width=True, hide_index=True)
st.line_chart(
    result["validation"].set_index("date")[[
        "actual", "model_prediction", "baseline_prediction", "weekly_prediction"
    ]],
    x_label="Tanggal", y_label="Unit per hari",
)
st.download_button(
    "⬇️ Download Rolling Backtest CSV",
    data=result["validation"].assign(
        date=result["validation"]["date"].dt.strftime("%Y-%m-%d")
    ).to_csv(index=False),
    file_name="stocksense_backtest_v50.csv", mime="text/csv",
)

st.subheader("5. Feature Importance")
st.bar_chart(result["importance"].set_index("feature")[["importance"]])
st.caption("Feature importance tidak membuktikan sebab-akibat.")

st.subheader("6. Inventory Decision — Versi 5.0")
d1, d2, d3, d4 = st.columns(4)
d1.metric("Safety Stock", f"{plan['safety_stock']:,} unit")
d2.metric("Reorder Point (ROP)", f"{plan['reorder_point']:,} unit")
d3.metric("Inventory Position", f"{plan['inventory_position']:,} unit")
d4.metric("Usulan Jumlah Pesan", f"{plan['recommended_order']:,} unit")

if plan["should_reorder"]:
    st.warning("📦 **Simulasi: perlu memesan ulang.** Inventory position sudah berada pada atau di bawah reorder point.")
else:
    st.success("✅ **Simulasi: belum perlu memesan ulang** berdasarkan pengaturan saat ini.")

st.write("**Rincian perhitungan**")
summary = pd.DataFrame([
    ("Prediksi permintaan selama lead time", f"{plan['expected_lead_demand']:,.2f} unit"),
    ("Target pelayanan siklus", f"{plan['service_level']}%"),
    ("Standar deviasi kesalahan prediksi harian", f"{plan['error_std_daily']:.3f} unit"),
    ("Rata-rata bias prediksi harian (aktual − prediksi)", f"{plan['error_bias_daily']:.3f} unit"),
    ("Safety stock selama lead time", f"{plan['safety_stock']:,} unit"),
    ("Reorder point", f"{plan['reorder_point']:,} unit"),
    ("Target inventory position (order-up-to)", f"{plan['order_up_to']:,} unit"),
    ("Stok tersedia + sudah dipesan − backorder", f"{plan['inventory_position']:,} unit"),
    ("Rekomendasi pemesanan baru", f"{plan['recommended_order']:,} unit"),
], columns=["Komponen", "Hasil"])
st.dataframe(summary, use_container_width=True, hide_index=True)

st.write(
    "**Cara membacanya:** jika *inventory position* ≤ *reorder point*, "
    "kita menghitung jumlah pesanan untuk menaikkan posisi stok ke "
    "*order-up-to level* yang mencakup lead time dan periode tambahan."
)
st.latex(r"ROP = \lceil D_L + z\sqrt{L\sigma_e^2 + (\bar d\sigma_L)^2}\rceil")
st.latex(r"IP = Stok_{tersedia} + Stok_{dipesan} - Backorder")
st.caption(
    "D_L = prediksi permintaan saat lead time; L = lead time; "
    "σ_e = standar deviasi error harian dari rolling backtest; "
    "σ_L = asumsi standar deviasi lead time supplier; z = faktor service level. "
    "Order-up-to dihitung untuk lead time + cakupan tambahan dengan formula ketidakpastian serupa."
)

if abs(plan["error_bias_daily"]) > max(1.0, plan["error_std_daily"] * 0.5):
    st.warning(
        "Bias prediksi rata-rata cukup besar. Safety stock memakai variasi error, "
        "jadi belum mengoreksi bias sistematis model."
    )

report = {
    "project": "StockSense AI",
    "version": APP_VERSION,
    "product": product,
    "history_end_date": str(history_end.date()),
    "forecast_method": "Random Forest",
    "best_backtest_method": result["best_method"],
    "mae_random_forest": round(result["model_mae"], 3),
    "inventory_plan": plan,
    "disclaimer": "Data dapat fiktif; ini simulasi, bukan keputusan pembelian otomatis.",
}
st.download_button(
    "⬇️ Download Inventory Report JSON",
    data=json.dumps(report, ensure_ascii=False, indent=2),
    file_name="stocksense_inventory_report_v50.json", mime="application/json",
)

with st.expander("🔬 Asumsi, batasan, dan keamanan keputusan"):
    st.write(
        "Safety stock menggunakan pendekatan normal, error backtest diasumsikan "
        "cukup mewakili ketidakpastian masa depan, dan error harian dianggap "
        "independen. Target cycle service level bukan jaminan ketersediaan stok."
    )
    st.write(
        "Stok dalam pemesanan dimasukkan ke inventory position. Tanggal tiba "
        "pesanan sebelumnya tidak diketahui; jangan menafsirkan hasil sebagai "
        "jaminan tidak akan stockout sebelum pasokan tiba."
    )
    st.write(
        "Belum memperhitungkan promosi, musim/libur khusus, keterbatasan supplier, "
        "biaya pemesanan, minimum order quantity, barang rusak, dan stok historis "
        "yang habis sehingga penjualan tidak mencerminkan permintaan sebenarnya."
    )
    st.write(
        "Model selalu dilatih ulang dari histori dataset; hari pertama prediksi "
        "adalah setelah tanggal akhir dataset, bukan hari ini jika datanya lama. "
        "Kebijakan pemesanan harus diverifikasi sebelum digunakan di bisnis nyata."
    )

st.divider()
st.caption("StockSense AI v5.0 • Machine Learning Portfolio • Demo, not a live inventory system")


# ============================================
# V4: simpan hasil analisis demo ke SQLite lokal
# ============================================
st.subheader("7. Simpan Snapshot Analisis — Versi 5.0")
if source == "Data demo":
    st.write(
        "Simpan hasil ini untuk dilihat pada **Inventory Dashboard** dan **Riwayat SQLite**. "
        "Hanya ringkasan metrik dan keputusan stok dari dataset fiktif yang disimpan."
    )
    if st.button("💾 Simpan Analisis Data Demo ke SQLite"):
        try:
            settings = {
                "on_hand": int(on_hand), "on_order": int(on_order),
                "backorders": int(backorders), "lead_time": int(lead_time),
                "review_days": int(review_days), "service_level": int(service_level),
                "lead_time_std": float(lead_time_std),
            }
            run_id = save_run(
                DB_FILE,
                demo_snapshot(product, settings, result, plan, str(history_end.date())),
            )
            st.success(f"Snapshot demo tersimpan! ID SQLite: {run_id}. Buka Inventory Dashboard pada sidebar.")
        except (ValueError, TypeError, KeyError, OSError, sqlite3.Error) as exc:
            st.error(f"Gagal menyimpan snapshot: {exc}")
else:
    st.info(
        "Untuk melindungi data yang mungkin sensitif, hasil dari CSV unggahan **tidak** "
        "disimpan ke database demo bersama. Kamu tetap dapat mengunduh report JSON di atas."
    )

st.caption(
    "SQLite pada komputer lokal dapat menyimpan data antar sesi. "
    "Pada Streamlit Community Cloud, file database bisa hilang ketika aplikasi restart. "
    "Untuk data produksi diperlukan database eksternal dan autentikasi pengguna."
)
