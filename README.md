# Olist Delivery Risk AI — UAP Machine Learning

Aplikasi web untuk memprediksi risiko keterlambatan pengiriman pesanan e-commerce menggunakan **Feedforward Neural Network (MLP)** dan **XGBoost**, dengan penjelasan model XGBoost menggunakan **SHAP**.

## 1. Sumber dan syarat dataset

Sumber: [Brazilian E-Commerce Public Dataset by Olist — Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce).

Lembar UAP meminta data tabular minimal 50.000 baris dan 12 kolom. Proses proyek ini menggabungkan beberapa tabel Olist menjadi satu baris per pesanan, lalu membentuk lebih dari 12 fitur.

Unduh ZIP dataset dari Kaggle, ekstrak, lalu letakkan file berikut secara langsung di `data/raw/`:

```text
data/raw/
├── olist_orders_dataset.csv
├── olist_order_items_dataset.csv
├── olist_customers_dataset.csv
├── olist_products_dataset.csv
├── olist_sellers_dataset.csv
├── olist_order_payments_dataset.csv
└── product_category_name_translation.csv
```

`olist_geolocation_dataset.csv` tidak diperlukan pada versi ini. `olist_order_reviews_dataset.csv` sengaja tidak digunakan sebagai fitur karena review terjadi setelah pengiriman sehingga berpotensi menyebabkan data leakage.

Opsional, unduh melalui Kaggle CLI (akun dan token Kaggle harus sudah dikonfigurasi):

```bash
pip install kaggle
kaggle datasets download -d olistbr/brazilian-ecommerce -p data/raw --unzip
```

## 2. Persiapan environment

Disarankan Python 3.11.

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Apabila PowerShell menolak aktivasi environment, jalankan terminal baru atau gunakan:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Alternatif menggunakan PDM

File `pyproject.toml` sudah disediakan. Dengan Python 3.11 terpasang, jalankan:

```powershell
pdm use -f "C:\Users\YUSRON\AppData\Local\Programs\Python\Python311\python.exe"
pdm install
pdm run python -m src.prepare_data
pdm run python -m src.train
pdm run streamlit run app.py
```

## 3. Menjalankan pipeline

Jalankan dari folder utama proyek (`olist_delivery_risk`):

```bash
python -m src.prepare_data
python -m src.train
streamlit run app.py
```

Urutan proses:

1. `prepare_data.py` membaca dan menggabungkan tabel transaksi, pelanggan, produk, penjual, dan pembayaran.
2. Target `is_late` dibuat dari perbandingan tanggal aktual diterima pelanggan dengan tanggal estimasi.
3. Data disaring ke pesanan berstatus delivered dengan tanggal target lengkap.
4. Preprocessing menggunakan median imputation + standardization untuk numerik dan most-frequent imputation + one-hot encoding untuk kategorikal.
5. Data dibagi kronologis 80:20. Dua puluh persen pesanan dengan waktu pembelian terbaru menjadi data uji.
6. MLP dan XGBoost dilatih, lalu dievaluasi menggunakan accuracy, precision, recall, F1-score, ROC-AUC, dan confusion matrix.
7. SHAP TreeExplainer menghasilkan feature importance global dan penjelasan untuk satu prediksi XGBoost pada aplikasi.

## 4. Definisi target dan pencegahan data leakage

- `is_late = 1`: `order_delivered_customer_date > order_estimated_delivery_date`.
- `is_late = 0`: pesanan diterima pada atau sebelum tanggal estimasi.
- Hanya pesanan `delivered` dengan kedua tanggal tersebut yang digunakan untuk membentuk label.
- Kolom tanggal aktual diterima pelanggan, tanggal pengiriman ke kurir, status akhir, ID pesanan, dan ulasan tidak menjadi fitur model.
- Fitur input merepresentasikan informasi yang secara masuk akal diketahui pada saat pemesanan, seperti waktu pembelian, tanggal estimasi, karakteristik barang, lokasi tingkat negara bagian, dan pembayaran.

**Batasan interpretasi:** eksperimen ini merupakan simulasi prediksi berdasarkan data historis. Beberapa variabel pembayaran dan tenggat penjual mungkin tersedia setelah langkah checkout pada sistem nyata. Untuk penggunaan produksi, definisikan dengan tegas kapan prediksi dibuat dan pastikan setiap fitur sudah tersedia pada waktu tersebut.

## 5. Model yang digunakan

### Feedforward Neural Network (MLP)

MLP memiliki dua hidden layer (128 dan 64 neuron), aktivasi ReLU, optimizer Adam, dan early stopping. Model mempelajari hubungan non-linear melalui bobot antar-neuron. Bobot sampel kelas diseimbangkan saat training agar kelas terlambat yang lebih sedikit tetap diperhatikan.

### XGBoost

XGBoost adalah algoritma gradient-boosted decision trees. Model membangun pohon secara bertahap untuk memperbaiki kesalahan model sebelumnya. `scale_pos_weight` digunakan untuk membantu menangani ketidakseimbangan kelas.

Catatan akademik: XGBoost bukan deep neural network, tetapi secara eksplisit dicantumkan sebagai contoh model untuk data tabular pada lembar UAP. MLP memenuhi komponen Feedforward Neural Network.

## 6. Evaluasi

Metrik disimpan di `artifacts/metrics.json`.

- Accuracy: proporsi seluruh prediksi yang benar.
- Precision: proporsi prediksi terlambat yang benar-benar terlambat.
- Recall: proporsi pesanan terlambat yang berhasil ditemukan model.
- F1-score: rata-rata harmonik precision dan recall.
- ROC-AUC: kemampuan model membedakan kelas pada berbagai threshold.

Karena jumlah pesanan tepat waktu dan terlambat dapat tidak seimbang, jangan menyimpulkan model terbaik hanya dari accuracy. Perhatikan terutama recall, precision, F1-score, dan ROC-AUC.

## 7. SHAP

Aplikasi menggunakan `shap.TreeExplainer` pada XGBoost:

- Global SHAP: fitur yang secara rata-rata paling berkontribusi terhadap prediksi pada sampel data uji.
- Local SHAP: waterfall plot untuk menjelaskan satu prediksi dari input pengguna.
- Nilai SHAP positif mendorong output model ke arah kelas terlambat; nilai negatif mendorong ke arah kelas tepat waktu.

## 8. Struktur proyek

```text
olist_delivery_risk/
├── app.py
├── requirements.txt
├── README.md
├── data/
│   ├── raw/                 # CSV dari Kaggle (tidak masuk Git)
│   └── processed/           # dataset hasil feature engineering
├── artifacts/               # model, preprocessor, metrics, SHAP
└── src/
    ├── __init__.py
    ├── config.py
    ├── prepare_data.py
    └── train.py
```

## 9. File yang penting untuk demonstrasi

- `artifacts/metrics.json`: hasil metrik masing-masing model.
- `artifacts/shap_global_importance.png`: visualisasi pengaruh fitur global.
- `artifacts/shap_global_importance.csv`: nilai rata-rata absolut SHAP.
- `artifacts/mlp_model.joblib`, `artifacts/xgb_model.joblib`: model terlatih.
- `artifacts/preprocessor.joblib`: preprocessing yang sama dengan saat training.

## 10. Sumber

Dataset: Olist, *Brazilian E-Commerce Public Dataset* (Kaggle). Ikuti atribusi dan ketentuan lisensi yang tertera pada halaman dataset saat mendistribusikan hasil.
