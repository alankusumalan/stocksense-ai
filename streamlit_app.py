"""StockSense AI v0.1 — Streamlit inventory demand forecasting demo."""

import hashlib
from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st

from forecast_engine import (
    evaluate_and_forecast,
    prepare_sales_data,
    reorder_quantity,
)

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_CSV = BASE_DIR / "sample_data" / "sales_history.csv"

st.set_page_config(
    page_title="StockSense AI | Demand Forecasting",
    page_icon="📦",
    layout="wide",
)

st.title("📦 StockSense AI")
st.caption("Demand Forecasting & Inventory Planning • Versi 0.1")
st.write(
    "Prediksi penjualan harian menggunakan **Random Forest**, "
    "uji akurasi pada 28 hari historis terakhir, dan simulasi restock."
)
st.info(
    "🧪 Ini proyek portofolio dengan **data penjualan fiktif**. "
    "Prediksi dan rekomendasi restock hanya simulasi, bukan keputusan pembelian otomatis."
)

with st.sidebar:
    st.header("⚙️ Sumber Data")
    source = st.radio("Pilih data", ["Data demo", "Upload CSV saya"])
    uploaded = None
    if source == "Upload CSV saya":
        uploaded = st.file_uploader(
            "Unggah CSV penjualan harian", type=["csv"],
            help="Kolom wajib: date, product, units_sold. "
            "Minimal 120 tanggal berurutan per produk.",
        )
    st.divider()
    st.caption("Teknologi: Python • Pandas • scikit-learn • Streamlit")
    st.caption("Tanpa API key. Model dilatih saat tombol Analisis ditekan.")

if source == "Upload CSV saya" and uploaded is None:
    st.warning("Unggah CSV dahulu, atau pilih Data demo di sidebar.")
    st.stop()

try:
    if uploaded is not None:
        raw_data = pd.read_csv(BytesIO(uploaded.getvalue()))
    else:
        raw_data = pd.read_csv(SAMPLE_CSV)
    data = prepare_sales_data(raw_data)
except (ValueError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
    st.error(f"Data CSV tidak valid: {exc}")
    st.stop()

with st.expander("📄 Lihat format data dan aturan validasi"):
    st.code("date,product,units_sold\n2026-11-28,Botol Minum Outdoor,20\n2026-11-29,Botol Minum Outdoor,25")
    st.write(
        "Satu baris per **tanggal dan produk**. Nama produk harus konsisten, "
        "tanggal berformat YYYY-MM-DD, dan penjualan berupa bilangan bulat "
        "nonnegatif. Tidak boleh ada tanggal yang hilang pada riwayat satu produk."
    )
    st.download_button(
        "⬇️ Unduh contoh dataset CSV",
        data=SAMPLE_CSV.read_bytes(),
        file_name="stocksense_sample_sales.csv",
        mime="text/csv",
    )

products = sorted(data["product"].unique().tolist())
data_key = hashlib.sha256(data.to_csv(index=False).encode("utf-8")).hexdigest()

st.subheader("1. Atur simulasi")
with st.form("analysis_form"):
    col1, col2 = st.columns(2)
    with col1:
        product = st.selectbox("Produk", products)
        horizon = st.slider("Horizon prediksi / lead time (hari)", 1, 30, 7)
    with col2:
        current_stock = st.number_input("Stok tersedia (unit)", min_value=0, max_value=1000000, value=80, step=1)
        safety_buffer = st.number_input("Buffer stok tambahan (unit)", min_value=0, max_value=1000000, value=15, step=1)
    submitted = st.form_submit_button("🔍 Analisis & Prediksi Stok", type="primary")

selection = {
    "data_key": data_key,
    "product": product,
    "horizon": int(horizon),
    "current_stock": int(current_stock),
    "safety_buffer": int(safety_buffer),
}

product_data = data.loc[data["product"] == product].copy().sort_values("date")
st.caption(
    f"Data {product}: {len(product_data)} hari "
    f"({product_data['date'].iloc[0].date()} sampai {product_data['date'].iloc[-1].date()})."
)

st.subheader("2. Riwayat penjualan")
history_chart = product_data.tail(90).set_index("date")[["units_sold"]]
st.line_chart(history_chart, x_label="Tanggal", y_label="Unit terjual")

if submitted:
    try:
        with st.spinner("Melatih dan menguji model forecasting..."):
            analysis = evaluate_and_forecast(product_data, int(horizon))
        st.session_state["forecast_result"] = {
            "selection": selection,
            "analysis": analysis,
        }
    except ValueError as exc:
        st.error(f"Analisis gagal: {exc}")
        st.session_state.pop("forecast_result", None)

saved = st.session_state.get("forecast_result")
if saved is None or saved["selection"] != selection:
    st.info("Tekan **Analisis & Prediksi Stok** untuk melihat hasil pada pengaturan ini.")
    st.stop()

result = saved["analysis"]
forecast = result["future"]
predicted_units = result["total_forecast"]
restock = reorder_quantity(predicted_units, int(current_stock), int(safety_buffer))

st.subheader("3. Hasil prediksi")
c1, c2, c3 = st.columns(3)
c1.metric(f"Permintaan {horizon} hari (perkiraan)", f"{predicted_units:.1f} unit")
c2.metric("Stok saat ini", f"{current_stock:,} unit")
c3.metric("Usulan restock (simulasi)", f"{restock:,} unit")

st.caption(
    "Formula: MAX(0, pembulatan ke atas [total prediksi + buffer − stok saat ini]). "
    "Belum menghitung pesanan masuk, variasi lead time supplier, atau ketidakpastian model."
)

st.line_chart(forecast.set_index("date")[["predicted_units"]], x_label="Tanggal", y_label="Prediksi unit")
st.dataframe(
    forecast.assign(predicted_units=forecast["predicted_units"].round(1)),
    use_container_width=True,
    hide_index=True,
)
st.download_button(
    "⬇️ Download Prediksi CSV",
    data=forecast.assign(date=forecast["date"].dt.strftime("%Y-%m-%d")).to_csv(index=False),
    file_name="stocksense_forecast.csv",
    mime="text/csv",
)

st.subheader("4. Evaluasi pada 28 hari historis terakhir")
m1, m2, m3 = st.columns(3)
m1.metric("MAE Random Forest", f"{result['model_mae']:.2f} unit/hari")
m2.metric("MAE Baseline 7 hari", f"{result['baseline_mae']:.2f} unit/hari")
m3.metric("WAPE Random Forest", "Tidak tersedia" if result["wape"] is None else f"{result['wape']:.1f}%")

if result["model_mae"] < result["baseline_mae"]:
    st.success("Pada backtest ini, Random Forest mengungguli baseline sederhana.")
else:
    st.warning("Pada backtest ini, baseline sama baiknya atau lebih akurat dari Random Forest. Jangan menganggap ML selalu lebih bagus.")

validation = result["validation"].set_index("date")
st.line_chart(
    validation[["actual", "model_prediction", "baseline_prediction"]],
    x_label="Tanggal", y_label="Unit per hari",
)
with st.expander("🔬 Metodologi evaluasi (penting untuk AI Engineer)"):
    st.write(
        "Model evaluasi dilatih hanya memakai data sampai **sebelum** 28 hari uji. "
        "Lalu 28 hari tersebut diprediksi berturut-turut dengan **recursive forecasting**, "
        "tanpa memasukkan penjualan aktual masa uji ke fitur prediksi. "
        "Baseline memakai rata-rata penjualan 7 hari terakhir sebelum periode uji. "
        "MAE lebih kecil berarti rata-rata kesalahan lebih kecil. "
        "WAPE tidak tersedia jika total penjualan aktual pada periode uji adalah nol."
    )
    st.write(
        "Sesudah evaluasi, model baru dilatih ulang memakai **seluruh** histori "
        "untuk memprediksi tanggal setelah hari terakhir di CSV. "
        "Satu periode uji belum membuktikan akurasi pada semua situasi."
    )
    st.dataframe(result["validation"], use_container_width=True, hide_index=True)

st.divider()
st.caption("StockSense AI v0.1 • Portfolio learning project • Demo dataset is synthetic")
