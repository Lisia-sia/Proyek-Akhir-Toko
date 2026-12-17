APLIKASI STREAMLIT - KLASIFIKASI KELARISAN PRODUK TOKO KELONTONG (K-NN)
=======================================================================
Isi folder:
  app.py            aplikasi Streamlit (input -> proses -> output)
  knn_model.py      class KNNClassifier & Evaluator (K-NN native, NumPy)
  knn_toko.pkl      model hasil latih (dibuat oleh notebook)
  Data_Toko.csv     data 99 produk (cadangan: model dilatih ulang jika .pkl gagal dimuat)
  requirements.txt  daftar library

MENJALANKAN DI KOMPUTER SENDIRI
  1. Ekstrak zip, buka terminal/CMD di folder itu (di VS Code: File > Open Folder, lalu Terminal > New Terminal).
  2. pip install -r requirements.txt
  3. streamlit run app.py      (jika gagal: python -m streamlit run app.py)
  4. Browser terbuka di http://localhost:8501. Hentikan dengan Ctrl+C.
  Jangan klik tombol Run (segitiga) di VS Code: itu tidak membuka halaman web.

MEMBAGIKAN SECARA PUBLIK (opsional): Streamlit Community Cloud (gratis)
  Unggah semua file ke repository GitHub publik, buka share.streamlit.io, pilih repository,
  isi Main file path = app.py, lalu Deploy.

CONTOH INPUT UNTUK DEMO (harga beli, harga jual, stok, terjual/bulan)
  27000, 29000, 15, 100  -> LARIS         (voting 5/0/0)
  5500, 7000, 12, 28     -> CUKUP LARIS   (voting Laris 1, Cukup Laris 4)
  8000, 9000, 20, 8      -> KURANG LARIS  (voting 0/0/5)
