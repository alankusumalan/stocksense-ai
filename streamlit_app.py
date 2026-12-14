"""StockSense AI 3.0 — demand forecasting and transparent inventory decisions."""

from __future__ import annotations

import hashlib
import json
from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st

from forecast_engine import evaluate_and_forecast, prepare_sales_data
from inventory_engine import calculate_inventory_plan

APP_VERSION = "3.0"
BASE_DIR = Path(__file__).resolve().parent
SAMPLE_CSV = BASE_DIR / "sample_data" / "sales_history.csv"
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
st.caption("Demand Forecasting • Rolling Backtest • Inventory Decisions | Versi 3.0")
st.write(
    "Prediksi penjualan dengan **Random Forest** dan simulasikan keputusan stok "
    "menggunakan **safety stock**, **reorder point**, dan **supplier lead time**."
)
st.info(
    "🧪 Ini proyek portofolio. Data demo bersifat **fiktif**, bukan stok atau "
    "perkiraan penjualan real-time. Keputusan pemesanan tetap perlu diperiksa manusia."
)

with st.sidebar:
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
                    "dengan versi 3.0. Key yang belum tersedia: " + ", ".join(sorted(missing_keys))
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
        st.session_state["stock_v30_result"] = {
            "selection": selection, "analysis": analysis, "plan": plan,
        }
    except (ValueError, KeyError, TypeError) as exc:
        st.session_state.pop("stock_v30_result", None)
        st.error(f"Analisis gagal: {exc}")

saved = st.session_state.get("stock_v30_result")
if saved is None or saved.get("selection") != selection:
    st.info("Klik **Analisis Prediksi & Keputusan Stok** untuk menghitung hasil pada pengaturan ini.")
    st.stop()

result = saved.get("analysis", {})
plan = saved.get("plan", {})
if REQUIRED_RESULT_KEYS.difference(result) or not {"reorder_point", "recommended_order", "safety_stock"}.issubset(plan):
    st.session_state.pop("stock_v30_result", None)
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
    file_name="stocksense_forecast_v30.csv", mime="text/csv",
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
    file_name="stocksense_backtest_v30.csv", mime="text/csv",
)

st.subheader("5. Feature Importance")
st.bar_chart(result["importance"].set_index("feature")[["importance"]])
st.caption("Feature importance tidak membuktikan sebab-akibat.")

st.subheader("6. Inventory Decision — Versi 3.0")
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
    file_name="stocksense_inventory_report_v30.json", mime="application/json",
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
st.caption("StockSense AI v3.0 • Machine Learning Portfolio • Demo, not a live inventory system")
