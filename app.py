# app.py - Aplikasi Streamlit: Klasifikasi Tingkat Kelarisan Produk Toko Kelontong (K-NN)
# Jalankan:  streamlit run app.py
import joblib
import pandas as pd
import streamlit as st
from knn_model import KNNClassifier, latih_dari_csv   # class harus diimport agar .pkl dapat dimuat

st.set_page_config(page_title="K-NN Kelarisan Produk Toko", page_icon="🛒")


@st.cache_resource
def muat_model():
    try:
        return joblib.load("knn_toko.pkl")                      # model hasil notebook
    except Exception:
        return latih_dari_csv("Data_Toko.csv", k=5)             # cadangan: latih ulang dari CSV


@st.cache_data
def muat_nama():
    try:
        return pd.read_csv("Data_Toko.csv").set_index("ID")["Nama_Produk"].to_dict()
    except Exception:
        return {}


model, nama = muat_model(), muat_nama()
mn, mx = model.min_, model.max_

st.title("🛒 Prediksi Kelarisan Produk Toko")
st.write("Sistem pendukung keputusan berbasis **K-Nearest Neighbor** (Euclidean Distance, K = %d) "
         "untuk menentukan produk **Laris, Cukup Laris, atau Kurang Laris**. Isi data produk lalu klik **Prediksi**." % model.k)

c1, c2 = st.columns(2)
harga_beli = c1.number_input("Harga beli (Rp)", 0, 1000000, 5000, step=500)
harga_jual = c2.number_input("Harga jual (Rp)", 0, 1000000, 6000, step=500)
stok = c1.number_input("Stok rata-rata (unit)", 1, 1000, 20, step=1)
terjual = c2.number_input("Terjual per bulan (unit)", 0, 5000, 30, step=1)

# fitur turunan (sama dengan kolom pada data)
selisih = harga_jual - harga_beli
laba = selisih * terjual
margin = selisih / harga_jual if harga_jual > 0 else 0.0
perputaran = terjual / stok

if st.button("Prediksi"):
    if harga_jual < harga_beli:
        st.warning("Harga jual lebih kecil dari harga beli (rugi). Pastikan input sudah benar.")
    st.write("Fitur yang dihitung otomatis:")
    st.dataframe(pd.DataFrame({"Terjual/bulan": [terjual], "Laba/bulan (Rp)": [laba],
                               "Perputaran stok": [round(perputaran, 2)], "Margin": [round(margin, 3)]}), hide_index=True)
    hasil, suara, tabel = model.detail([terjual, laba, perputaran, margin])
    warna = {"Laris": st.success, "Cukup Laris": st.warning, "Kurang Laris": st.error}
    warna[hasil](f"Hasil klasifikasi: **{hasil.upper()}**")
    st.write("Hasil voting dari %d tetangga terdekat:" % model.k, suara)
    tabel = tabel.copy()
    tabel.insert(2, "Nama produk", tabel["ID"].map(nama))
    st.write("Produk lama yang paling mirip (dasar keputusan):")
    st.dataframe(tabel, hide_index=True)
    masuk = [mn[0] <= terjual <= mx[0], mn[1] <= laba <= mx[1], mn[2] <= perputaran <= mx[2], mn[3] <= margin <= mx[3]]
    if not all(masuk):
        st.info("Catatan: ada nilai di luar rentang data latih, hasil prediksi kurang andal.")

st.caption("Model dilatih dari data 99 produk toko kelontong (80 data latih). Akurasi pada 19 data uji sekitar 73,7%. "
           "Hasil adalah pendukung keputusan, bukan pengganti penilaian pemilik toko.")
