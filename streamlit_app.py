"""StockSense AI 6.0 — ML evaluation, experiment registry, scenarios, and inventory."""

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
from experiment_engine import (
    compare_backtest_methods, experiment_table,
    save_demo_experiment, list_demo_experiments,
)
from scenario_engine import compare_scenarios, scenario_table

APP_VERSION = "6.0"
BASE_DIR = Path(__file__).resolve().parent
SAMPLE_CSV = BASE_DIR / "sample_data" / "sales_history.csv"
DB_FILE = BASE_DIR / "runtime" / "stocksense_demo.db"
SESSION_KEY = "stock_v60_result"
MONITOR_SESSION_KEY = "stock_v60_monitoring"
EXPERIMENT_SESSION_KEY = "stock_v60_experiment"
SCENARIO_SESSION_KEY = "stock_v60_scenario"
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
st.caption("Demand Forecasting • Inventory • Monitoring • Experiment Lab | Versi 6.0")
st.write(
    "Prediksi penjualan dengan **Random Forest** dan simulasikan keputusan stok "
    "menggunakan **safety stock**, **reorder point**, dan **supplier lead time**. "
    "Versi 6.0 menambahkan perbandingan eksperimen dan simulasi skenario biaya pemesanan."
)
st.info(
    "🧪 Ini proyek portofolio. Data demo bersifat **fiktif**, bukan stok atau "
    "perkiraan penjualan real-time. Keputusan pemesanan tetap perlu diperiksa manusia."
)

with st.sidebar:
    page = st.radio("Halaman", [
        "📈 Analisis Produk", "📊 Inventory Dashboard", "🗄️ Riwayat SQLite",
        "🧪 Model Monitoring", "🔬 Experiment Lab", "💸 Scenario Simulator",
    ])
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


# ==========================================
# STOCKSENSE 6.0 — REPRODUCIBLE EXPERIMENT LAB
# ==========================================
if page == "🔬 Experiment Lab":
    st.subheader("🔬 Experiment Lab — Bandingkan 3 Metode")
    st.write(
        "Random Forest, rata-rata tujuh hari, dan pola minggu lalu dibandingkan "
        "pada **baris dan tanggal rolling backtest yang sama**. "
        "Perbandingan ini bukan hasil data penjualan di masa depan."
    )
    with st.form("experiment_form"):
        chosen_product = st.selectbox("Produk untuk benchmark", products)
        run_experiment = st.form_submit_button("🔬 Jalankan Benchmark", type="primary")

    experiment_selection = {"version": APP_VERSION, "dataset_hash": data_hash, "product": chosen_product}
    if run_experiment:
        try:
            with st.spinner("Menghitung rolling backtest dan membandingkan metode..."):
                group = data.loc[data["product"] == chosen_product].sort_values("date").copy()
                analysis = evaluate_and_forecast(group, horizon=14)
                report = compare_backtest_methods(analysis)
            st.session_state[EXPERIMENT_SESSION_KEY] = {
                "selection": experiment_selection, "report": report,
            }
            st.success("Benchmark selesai. Gunakan metrik berikut untuk membandingkan model.")
        except (ValueError, KeyError, TypeError) as exc:
            st.session_state.pop(EXPERIMENT_SESSION_KEY, None)
            st.error(f"Benchmark gagal: {exc}")

    stored_experiment = st.session_state.get(EXPERIMENT_SESSION_KEY)
    if stored_experiment and stored_experiment.get("selection") == experiment_selection:
        report = stored_experiment["report"]
        table = experiment_table(report)
        st.metric("MAE terbaik pada data backtest", f"{report['ranking'][0]['mae']:.2f} unit/hari")
        st.write(f"**Metode dengan MAE terkecil:** {report['champion']}")
        st.caption(
            f"{report['fold_count']} fold • {report['test_rows']} hari uji • "
            f"{report['test_start']} hingga {report['test_end']}. "
            "Pemenang backtest belum tentu terbaik untuk periode mendatang."
        )
        st.dataframe(table, use_container_width=True, hide_index=True)
        st.bar_chart(table.set_index("Metode")[["MAE", "RMSE"]])
        with st.expander("Lihat MAE masing-masing fold"):
            st.dataframe(pd.DataFrame(report["fold_metrics"]), hide_index=True, use_container_width=True)
        st.download_button(
            "⬇️ Download Benchmark CSV", table.to_csv(index=False).encode("utf-8-sig"),
            file_name="stocksense_experiment_v60.csv", mime="text/csv",
        )
        st.download_button(
            "⬇️ Download Benchmark JSON",
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
            file_name="stocksense_experiment_v60.json", mime="application/json",
        )
        if source == "Data demo":
            if st.button("💾 Simpan eksperimen Data demo ke SQLite"):
                try:
                    saved_id = save_demo_experiment(DB_FILE, {
                        "source": "Data demo", "product": chosen_product,
                        "dataset_hash": data_hash, "report": report,
                    })
                    st.success(f"Eksperimen demo tersimpan sebagai ID {saved_id}.")
                except (ValueError, OSError, sqlite3.Error) as exc:
                    st.error(f"Gagal menyimpan eksperimen demo: {exc}")
        else:
            st.info("Hasil CSV unggahan hanya ditampilkan pada sesi ini dan dapat diunduh; tidak disimpan ke SQLite bersama.")
    else:
        st.info("Klik **Jalankan Benchmark** untuk melihat perbandingan metode pada produk yang dipilih.")

    st.divider()
    st.write("**Riwayat eksperimen data demo (SQLite lokal)**")
    st.warning(
        "Log ini berisi metrik dari **data fiktif saja**, dibagikan antarpengunjung, "
        "dan dapat hilang saat Streamlit Community Cloud restart. Jangan simpan data bisnis nyata."
    )
    try:
        experiment_runs = list_demo_experiments(DB_FILE, limit=100)
        if experiment_runs:
            history_rows = [{
                "ID": r["id"], "UTC": r["created_at"], "Produk": r["product"],
                "Champion MAE": r["champion"], "Fold": r["fold_count"],
                "Data": r["dataset_hash"][:12] + "...",
                "Versi": r["app_version"],
            } for r in experiment_runs]
            history_table = pd.DataFrame(history_rows)
            st.dataframe(history_table, use_container_width=True, hide_index=True)
            st.download_button(
                "⬇️ Backup Log Eksperimen JSON",
                json.dumps(experiment_runs, ensure_ascii=False, indent=2, allow_nan=False),
                file_name="stocksense_experiment_history_v60.json", mime="application/json",
            )
        else:
            st.info("Belum ada eksperimen demo yang disimpan.")
    except (OSError, sqlite3.Error) as exc:
        st.error(f"Database eksperimen tidak tersedia: {exc}")
    st.stop()


# ==========================================
# STOCKSENSE 6.0 — INVENTORY SCENARIO SIMULATOR
# ==========================================
if page == "💸 Scenario Simulator":
    st.subheader("💸 Inventory Scenario Simulator")
    st.write(
        "Bandingkan dampak target service level **90%, 95%, 98%, 99%** terhadap "
        "safety stock, reorder point, jumlah order, dan estimasi modal pemesanan."
    )
    st.warning(
        "Harga serta biaya yang dimasukkan hanyalah **asumsi latihan**. "
        "Simulasi tidak menghitung peluang stockout yang terkalibrasi, laba, atau rekomendasi pembelian aktual."
    )
    with st.form("scenario_form"):
        col1, col2 = st.columns(2)
        with col1:
            sc_product = st.selectbox("Produk untuk simulasi", products)
            sc_lead = st.slider("Lead time supplier (hari)", 1, 30, 7)
            sc_review = st.slider("Tambahan cakupan (hari)", 1, 14, 7)
            sc_std = st.number_input("Asumsi deviasi lead time (hari)", 0.0, 14.0, 1.0, step=0.5)
            sc_stock = st.number_input("Stok tersedia (unit)", min_value=0, max_value=1_000_000, value=80, step=1)
        with col2:
            sc_on_order = st.number_input("Stok dalam pemesanan (unit)", min_value=0, max_value=1_000_000, value=0, step=1)
            sc_backorders = st.number_input("Backorder (unit)", min_value=0, max_value=1_000_000, value=0, step=1)
            sc_price = st.number_input("Asumsi harga beli per unit (Rp)", min_value=0, max_value=1_000_000_000, value=100_000, step=10_000)
            sc_holding = st.number_input("Asumsi biaya simpan per unit per bulan (Rp)", min_value=0, max_value=1_000_000, value=1_000, step=500)
            sc_budget = st.number_input("Budget pemesanan (Rp)", min_value=0, max_value=1_000_000_000_000, value=40_000_000, step=1_000_000)
        run_scenarios = st.form_submit_button("💸 Bandingkan Empat Skenario", type="primary")

    scenario_selection = {
        "version": APP_VERSION, "dataset_hash": data_hash, "product": sc_product,
        "lead": sc_lead, "review": sc_review, "std": sc_std,
        "stock": sc_stock, "on_order": sc_on_order, "backorders": sc_backorders,
        "price": sc_price, "holding": sc_holding, "budget": sc_budget,
    }
    if run_scenarios:
        try:
            with st.spinner("Mengevaluasi model dan menghitung seluruh skenario..."):
                group = data.loc[data["product"] == sc_product].sort_values("date").copy()
                analysis = evaluate_and_forecast(group, horizon=int(sc_lead + sc_review))
                records = compare_scenarios(
                    analysis["future"], analysis["validation"],
                    on_hand=int(sc_stock), on_order=int(sc_on_order), backorders=int(sc_backorders),
                    lead_time_days=int(sc_lead), review_days=int(sc_review),
                    lead_time_std_days=float(sc_std), unit_purchase_cost=float(sc_price),
                    unit_holding_cost_month=float(sc_holding), purchasing_budget=float(sc_budget),
                )
            st.session_state[SCENARIO_SESSION_KEY] = {
                "selection": scenario_selection, "records": records,
                "history_end": str(group["date"].iloc[-1].date()),
            }
            st.success("Selesai menghitung empat skenario inventaris.")
        except (ValueError, KeyError, TypeError) as exc:
            st.session_state.pop(SCENARIO_SESSION_KEY, None)
            st.error(f"Simulasi gagal: {exc}")

    saved_scenarios = st.session_state.get(SCENARIO_SESSION_KEY)
    if not saved_scenarios or saved_scenarios.get("selection") != scenario_selection:
        st.info("Klik **Bandingkan Empat Skenario** untuk menghitung hasil sesuai parameter di atas.")
        st.stop()

    records = saved_scenarios["records"]
    scenario_df = scenario_table(records)
    within_budget = sum(row["Dalam budget"] for row in records)
    c1, c2, c3 = st.columns(3)
    c1.metric("Skenario", len(records))
    c2.metric("Skenario masuk budget", f"{within_budget}/{len(records)}")
    c3.metric("Akhir data historis", saved_scenarios["history_end"])
    st.dataframe(scenario_df, use_container_width=True, hide_index=True)
    st.write("**Perbandingan safety stock dan jumlah pemesanan (unit)**")
    st.bar_chart(scenario_df.set_index("Service level (%)")[["Safety stock (unit)", "Usulan order (unit)"]])
    st.write("**Modal pemesanan menurut target service level (Rp)**")
    st.bar_chart(scenario_df.set_index("Service level (%)")[["Modal pemesanan (Rp)"]])
    st.info(
        "Proksi biaya simpan = **target safety stock × asumsi biaya simpan per unit/bulan**, "
        "bukan total biaya inventaris yang benar-benar terjadi. Semakin tinggi service level "
        "biasanya memerlukan stok lebih besar, tetapi target tersebut tidak dijamin tercapai."
    )
    st.download_button(
        "⬇️ Download Skenario CSV", scenario_df.to_csv(index=False).encode("utf-8-sig"),
        file_name="stocksense_scenarios_v60.csv", mime="text/csv",
    )
    st.download_button(
        "⬇️ Download Skenario JSON",
        json.dumps({"product": sc_product, "assumptions": scenario_selection, "scenarios": records},
                   indent=2, ensure_ascii=False, allow_nan=False),
        file_name="stocksense_scenarios_v60.json", mime="application/json",
    )
    st.caption("Tidak ada order yang dikirim atau biaya yang dibayarkan. Seluruh hasil simulasi untuk latihan.")
    st.stop()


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
        file_name="stocksense_dashboard_v60.csv", mime="text/csv",
    )
    st.caption("Jumlah order adalah simulasi dari analisis terakhir; tidak ada pembelian otomatis.")
    st.stop()

if page == "🧪 Model Monitoring":
    st.subheader("🧪 Model Monitoring & Evaluation — Versi 6.0")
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
        st.info("Monitoring batch hanya untuk Data demo. Pilih 'Data demo' di sidebar.")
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
                        raise ValueError("Format forecast_engine.py belum cocok dengan aplikasi 6.0.")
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
        file_name="stocksense_monitoring_v60.csv", mime="text/csv",
    )
    st.download_button(
        "⬇️ Download Monitoring JSON",
        data=json.dumps(records, indent=2, ensure_ascii=False, allow_nan=False),
        file_name="stocksense_monitoring_v60.json", mime="application/json",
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
        file_name="stocksense_history_v60.csv", mime="text/csv",
    )
    st.download_button(
        "⬇️ Backup Riwayat JSON",
        data=json.dumps(records, indent=2, ensure_ascii=False, allow_nan=False),
        file_name="stocksense_history_v60.json", mime="application/json",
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
    file_name="stocksense_forecast_v60.csv", mime="text/csv",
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
    file_name="stocksense_inventory_report_v60.json", mime="application/json",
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
st.caption("StockSense AI v6.0 • Machine Learning Portfolio • Demo, not a live inventory system")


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
