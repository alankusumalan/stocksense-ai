"""StockSense AI v0.2 — rolling backtests and demand forecasting."""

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

# Hasil engine v0.2 wajib memuat informasi rolling backtest.
# Validasi kontrak data ini mencegah KeyError ketika file engine belum diperbarui
# atau ketika session_state masih menyimpan hasil dari versi sebelumnya.
REQUIRED_RESULT_KEYS = {
    "fold_count", "folds", "weekly_mae", "best_method", "importance",
    "model_mae", "baseline_mae", "wape", "validation", "future",
    "total_forecast",
}

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_CSV = BASE_DIR / "sample_data" / "sales_history.csv"

st.set_page_config(
    page_title="StockSense AI | Demand Forecasting",
    page_icon="📦",
    layout="wide",
)

st.title("📦 StockSense AI")
st.caption("Demand Forecasting & Inventory Planning • Versi 0.2")
st.write(
    "Prediksi penjualan harian menggunakan **Random Forest**, "
    "rolling backtest hingga 3 × 28 hari, dan simulasi restock."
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
            missing_keys = REQUIRED_RESULT_KEYS.difference(analysis)
            if missing_keys:
                raise ValueError(
                    "Versi forecast_engine.py tidak cocok dengan tampilan v0.2. "
                    "Timpa forecast_engine.py dengan file terbaru lalu jalankan analisis ulang. "
                    f"Informasi yang belum tersedia: {', '.join(sorted(missing_keys))}"
                )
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
missing_keys = REQUIRED_RESULT_KEYS.difference(result)
if missing_keys:
    # Hasil lama dalam session_state tidak kompatibel dengan versi baru.
    st.session_state.pop("forecast_result", None)
    st.warning(
        "Hasil analisis sesi sebelumnya memakai format lama. "
        "Klik **Analisis & Prediksi Stok** sekali lagi untuk membuat hasil terbaru. "
        "Jika peringatan berulang, timpa file forecast_engine.py dengan versi 0.2."
    )
    st.stop()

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

st.subheader("4. Rolling Backtest — beberapa periode waktu")
st.write(
    f"Model dievaluasi pada **{result['fold_count']} periode × 28 hari** "
    "secara berurutan. Setiap periode hanya menggunakan data yang lebih awal "
    "untuk pelatihan dan prediksi."
)
m1, m2, m3, m4 = st.columns(4)
m1.metric("MAE Random Forest", f"{result['model_mae']:.2f} unit/hari")
m2.metric("MAE Rata-rata 7 hari", f"{result['baseline_mae']:.2f} unit/hari")
m3.metric("MAE Pola Minggu Lalu", f"{result['weekly_mae']:.2f} unit/hari")
m4.metric("WAPE Random Forest", "Tidak tersedia" if result["wape"] is None else f"{result['wape']:.1f}%")

if result["best_method"] == "Random Forest":
    st.success("Random Forest memiliki MAE terkecil pada rolling backtest ini.")
else:
    st.warning(
        f"Metode terbaik dalam backtest ini: **{result['best_method']}**. "
        "Model ML yang lebih kompleks tidak selalu lebih akurat."
    )

st.write("**Hasil tiap periode pengujian**")
folds_display = result["folds"].copy()
for col in ["train_until", "test_start", "test_end"]:
    folds_display[col] = folds_display[col].dt.strftime("%Y-%m-%d")
st.dataframe(
    folds_display.round(2),
    use_container_width=True,
    hide_index=True,
)

st.write("**Aktual vs prediksi seluruh periode pengujian**")
validation = result["validation"].set_index("date")
st.line_chart(
    validation[["actual", "model_prediction", "baseline_prediction", "weekly_prediction"]],
    x_label="Tanggal", y_label="Unit per hari",
)

st.download_button(
    "⬇️ Download Hasil Backtest CSV",
    data=result["validation"].assign(
        date=result["validation"]["date"].dt.strftime("%Y-%m-%d")
    ).to_csv(index=False),
    file_name="stocksense_backtest_v02.csv",
    mime="text/csv",
)

st.subheader("5. Feature Importance — Random Forest")
st.write(
    "Menunjukkan fitur yang paling banyak digunakan model saat memprediksi. "
    "Ini **bukan** bukti sebab-akibat."
)
st.bar_chart(result["importance"].set_index("feature")[["importance"]])

with st.expander("🔬 Penjelasan metode dan batasan"):
    st.write(
        "Rolling-origin backtest menggunakan hingga tiga blok pengujian yang "
        "masing-masing berisi 28 hari. Model dilatih ulang hanya menggunakan "
        "data sebelum tiap blok. Perkiraan dalam blok dibuat secara rekursif, "
        "tanpa memasukkan penjualan aktual blok tersebut sebagai fitur."
    )
    st.write(
        "Dua baseline digunakan: rata-rata 7 hari terakhir dan pengulangan "
        "pola penjualan 7 hari terakhir. MAE lebih kecil berarti lebih baik. "
        "WAPE dihitung dari seluruh penjualan aktual dan tidak tersedia jika "
        "total aktual bernilai nol."
    )
    st.write(
        "Setelah backtest, Random Forest dilatih ulang dengan seluruh histori "
        "untuk memprediksi masa depan. Prediksi tanggal mengikuti akhir dataset, "
        "bukan otomatis mengikuti tanggal hari ini. Data demo berakhir 2026-11-30."
    )
    st.write(
        "Belum mempertimbangkan promosi, stok habis, hari libur, pesanan masuk, "
        "perubahan harga, dan ketidakpastian suplai. Usulan restock hanya simulasi."
    )

st.divider()
st.caption("StockSense AI v0.2 • Portfolio learning project • Synthetic demo data")
