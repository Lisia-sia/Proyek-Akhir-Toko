"""knn_model.py - K-NN native (NumPy) untuk klasifikasi tingkat kelarisan produk toko kelontong.
Dipakai bersama oleh notebook (training/evaluasi) dan app.py (Streamlit)."""
import numpy as np
import pandas as pd

FITUR_DEFAULT = ['Terjual_Per_Bulan', 'Laba_Bulan', 'Perputaran_Stok', 'Margin_Persen']
KELAS_DEFAULT = ['Laris', 'Cukup Laris', 'Kurang Laris']


class KNNClassifier:
    def __init__(self, k=5, fitur=None, kelas=None):
        self.k = k
        self.fitur = fitur or FITUR_DEFAULT
        self.kelas = kelas or KELAS_DEFAULT

    def fit(self, data, label):
        self.min_ = data[self.fitur].min().values.astype(float)
        self.max_ = data[self.fitur].max().values.astype(float)
        self.ids_ = data['ID'].values
        self.X_ = self._normalisasi(data[self.fitur].values.astype(float))
        self.y_ = np.asarray(label)
        return self

    def _normalisasi(self, X):                       # Min-Max: (x - min) / (maks - min)
        return (X - self.min_) / (self.max_ - self.min_)

    def jarak(self, x):                              # Euclidean Distance ke semua data latih
        return np.sqrt(((self.X_ - x) ** 2).sum(axis=1))

    def detail(self, x_mentah, k=None):
        k = k or self.k
        x = self._normalisasi(np.asarray(x_mentah, dtype=float))
        dist = self.jarak(x)
        urut = np.lexsort((np.arange(len(dist)), dist))       # ranking jarak terkecil
        tetangga = urut[:k]
        suara = {c: int((self.y_[tetangga] == c).sum()) for c in self.kelas}
        maks = max(suara.values())
        seri = [c for c in self.kelas if suara[c] == maks]
        hasil = next(self.y_[i] for i in tetangga if self.y_[i] in seri)   # seri -> kelas seri yang tetangganya terdekat
        tabel = pd.DataFrame({'Ranking': range(1, k + 1), 'ID': self.ids_[tetangga],
                              'Jarak': dist[tetangga].round(4), 'Kelas': self.y_[tetangga]})
        return hasil, suara, tabel

    def predict(self, data_mentah, k=None):
        return np.array([self.detail(r, k)[0] for r in data_mentah])


class Evaluator:
    """Evaluasi klasifikasi multiclass dengan pendekatan One-vs-All (sesuai materi 13)."""
    def __init__(self, aktual, prediksi, kelas):
        self.a, self.p, self.kelas = np.asarray(aktual), np.asarray(prediksi), kelas

    def confusion_matrix(self):                      # baris = Aktual, kolom = Prediksi
        return pd.DataFrame([[int(((self.a == i) & (self.p == j)).sum()) for j in self.kelas] for i in self.kelas],
                            index=pd.Index(self.kelas, name='Aktual'), columns=pd.Index(self.kelas, name='Prediksi'))

    def confusion_matrix_slide(self):                # baris = Prediksi, kolom = Aktual (format slide multiclass dosen)
        return self.confusion_matrix().T.rename_axis(index='Prediksi', columns='Aktual')

    def akurasi(self):
        return float((self.a == self.p).mean())

    def metrik(self):
        n = len(self.a)
        baris = []
        for c in self.kelas:
            tp = int(((self.a == c) & (self.p == c)).sum())
            fp = int(((self.a != c) & (self.p == c)).sum())
            fn = int(((self.a == c) & (self.p != c)).sum())
            tn = n - tp - fp - fn
            pr, rc = tp / (tp + fp), tp / (tp + fn)
            baris.append({'Kelas': c, 'TP': tp, 'FP': fp, 'FN': fn, 'TN': tn,
                          'Akurasi': (tp + tn) / n, 'Error rate': (fp + fn) / n,
                          'Presisi': pr, 'Recall': rc, 'Specificity': tn / (tn + fp),
                          'F1': 2 * pr * rc / (pr + rc)})
        return pd.DataFrame(baris).set_index('Kelas')


def latih_dari_csv(path_csv='Data_Toko.csv', k=5):
    """Membangun ulang model dari CSV (dipakai app.py jika file .pkl tidak bisa dimuat)."""
    df = pd.read_csv(path_csv)
    tr = df[df['Peran'] == 'Training'].reset_index(drop=True)
    return KNNClassifier(k=k).fit(tr, tr['Kelas'])
