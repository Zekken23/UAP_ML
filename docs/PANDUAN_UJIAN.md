# Panduan Singkat Demonstrasi UAP

## Alur presentasi (sekitar 5–7 menit)

1. **Masalah:** pengiriman terlambat dapat menurunkan kepuasan pelanggan. Sistem memperkirakan risiko keterlambatan dari data pesanan.
2. **Dataset:** Olist memiliki tabel transaksi yang saling berelasi. Satu baris data mentah tidak selalu berarti satu pesanan, karena tabel item dan pembayaran dapat memiliki beberapa baris untuk satu order.
3. **Target:** `is_late=1` jika tanggal aktual diterima pelanggan melewati tanggal estimasi; selain itu `0`. Hanya pesanan yang sudah delivered dan memiliki kedua tanggal yang dapat diberi label.
4. **Feature engineering:** tabel digabung menggunakan `order_id`, `customer_id`, `product_id`, dan `seller_id`. Item dan pembayaran diagregasi menjadi satu baris per order.
5. **Pencegahan leakage:** tanggal aktual pengiriman, review, dan status hasil tidak dipakai sebagai input. Tanggal aktual hanya digunakan untuk membuat target.
6. **Preprocessing:** numerik diimputasi median dan distandardisasi. Kategorikal diimputasi modus lalu One-Hot Encoding.
7. **Split:** data diurutkan berdasarkan waktu pembelian; 80% awal untuk training dan 20% terbaru untuk testing. Ini meniru skenario memprediksi pesanan yang datang di periode berikutnya.
8. **Model:** MLP mempelajari pola melalui neuron dan hidden layer. XGBoost menggabungkan banyak decision tree secara boosting.
9. **Evaluasi:** bandingkan accuracy, precision, recall, F1-score, ROC-AUC dan confusion matrix. Fokus pada F1 dan recall karena kelas terlambat berpotensi minoritas.
10. **SHAP:** menunjukkan kontribusi fitur untuk prediksi XGBoost. SHAP positif menggeser output ke kelas terlambat dan SHAP negatif menggeser ke kelas tepat waktu.
11. **Web:** pengguna memilih model, mengisi karakteristik pesanan, melihat probabilitas risiko, dan membaca SHAP waterfall untuk XGBoost.

## Pertanyaan yang mungkin ditanyakan asisten

**Mengapa memilih Olist?**
Karena data bersifat tabular, berisi puluhan ribu pesanan, dan mempunyai atribut order, customer, item, seller, produk, serta payment yang dapat digabung untuk mempelajari pola keterlambatan.

**Mengapa tabel perlu digabung?**
Informasi satu pesanan tersebar di beberapa tabel. `orders` menjadi tabel utama; `order_items` dan `order_payments` perlu diagregasi karena satu order bisa memiliki beberapa item atau transaksi pembayaran.

**Mengapa review tidak dipakai?**
Review baru ada setelah pelanggan menerima pesanan. Memasukkannya akan membuat model menggunakan informasi yang belum tersedia ketika prediksi seharusnya dibuat (data leakage).

**Mengapa hanya pesanan delivered?**
Label terlambat memerlukan tanggal aktual diterima pelanggan. Pesanan canceled atau belum delivered tidak mempunyai outcome lengkap untuk definisi target ini.

**Mengapa tidak memakai order_delivered_customer_date sebagai fitur?**
Kolom itu adalah hasil akhir yang justru ingin diprediksi. Memakainya akan membocorkan jawaban.

**Mengapa split berdasarkan waktu?**
Supaya data uji berasal dari periode lebih baru daripada data latih, sehingga pengujian lebih mendekati prediksi pada pesanan masa depan.

**Apa bedanya MLP dan XGBoost?**
MLP adalah neural network feedforward yang mempelajari representasi melalui bobot neuron. XGBoost adalah ensemble pohon keputusan yang dibangun secara boosting.

**Mengapa accuracy saja tidak cukup?**
Jika kelas tepat waktu jauh lebih banyak, model bisa mendapat accuracy tinggi dengan jarang mendeteksi keterlambatan. Recall, precision dan F1 membantu menilai kualitas deteksi kelas terlambat.

**Apa itu SHAP?**
SHAP mengukur kontribusi tiap fitur terhadap output model pada baseline tertentu. Waterfall plot menjelaskan faktor yang menaikkan atau menurunkan output untuk satu prediksi.

**Apakah XGBoost termasuk deep learning?**
Tidak. XGBoost merupakan gradient-boosted decision trees. Namun, pada lembar UAP tabular, XGBoost disebut sebagai contoh model yang dapat digunakan; MLP menjadi model Feedforward Neural Network dalam perbandingan ini.

## Catatan saat demo

- Jangan menyebut angka performa sebelum training berhasil. Ambil angka yang benar-benar muncul di aplikasi atau `artifacts/metrics.json`.
- Jangan menyimpulkan model X lebih unggul hanya karena accuracy lebih tinggi. Lihat F1, recall, precision, ROC-AUC, dan confusion matrix.
- Sampaikan bahwa hasil berasal dari data historis Olist tahun 2016–2018 dan belum tentu mewakili kondisi logistik saat ini.
- Jangan commit data mentah ke GitHub. Dataset Olist mempunyai ketentuan lisensi; cantumkan sumber dan periksa syarat lisensinya.
