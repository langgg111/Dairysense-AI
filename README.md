# DairySense AI: Klasifikasi Tingkat Penjualan Produk Susu Peternakan

## 1. Deskripsi Proyek
Proyek ini bertujuan memprediksi kategori tingkat penjualan produk susu peternakan (**Rendah / Low** atau **Tinggi / High**) menggunakan *Machine Learning* (**Random Forest**) dan *Deep Learning* (**Feedforward Neural Network / FNN**). Aplikasi web dibangun dengan **Streamlit** dengan antarmuka responsif, fitur **Light/Dark Mode**, simulasi *Soft Voting Ensemble*, riwayat simulasi, dan ekspor hasil prediksi ke CSV.

- **Jenis Data:** Data Tabel (Tabular)
- **Sumber Dataset:** Country Delight Dairy Sales & Inventory Dataset (Kaggle) — https://www.kaggle.com/datasets/shrutithakur13/dairy-sales-and-inventory-data
- **Ukuran Data Bersih:** 122.983 baris, 15 kolom (14 fitur input aktif + 1 target), dibagi menjadi 98.386 data latih dan 24.597 data uji (80:20).
- **Target Kelas:** `Quantity Sold (liters/kg)` yang dibagi menjadi 2 kelas seimbang menggunakan median data latih (`191.13`): `< 191.13` = **Rendah** (49.193 data latih), `>= 191.13` = **Tinggi** (49.193 data latih).
- **Pencegahan Data Leakage:** Kolom ID, tanggal mentah, serta fitur turunan langsung transaksi (`Product ID`, `Date`, `Production Date`, `Expiration Date`, `Approx. Total Revenue(INR)`, `Price per Unit (sold)`, `Quantity in Stock (liters/kg)`, `Reorder Quantity (liters/kg)`) dibuang sebelum pelatihan.

## 2. Langkah-langkah Instalasi
1. Clone repositori ini:
   ```bash
   git clone [https://github.com/langgg111/Dairysense-AI.git](https://github.com/langgg111/Dairysense-AI.git)
   cd Dairysense-AI
   ```
2. Pasang dependensi (Python 3.12):
   ```bash
   pip install -r requirements.txt
   ```
3. Jalankan aplikasi web Streamlit:
   ```bash
   streamlit run app.py
   ```

## 3. Deskripsi Model
- **Random Forest Classifier:** model *ensemble* berbasis *bagging* yang dibandingkan versi *Baseline* dan *Tuned* (`RandomizedSearchCV` dengan parameter terbaik: `n_estimators=100`, `max_depth=14`, `min_samples_split=10`, `min_samples_leaf=5`).
- **Feedforward Neural Network (FNN):** model *deep learning* (Dense 64 + Dropout → Dense 32 + Dropout → Sigmoid) menggunakan `StandardScaler` dan `EarlyStopping` (berhenti di 10 *epoch*).
- **Simulasi Soft Voting Ensemble:** rata-rata probabilitas prediksi Random Forest (Tuned) dan FNN pada antarmuka web.

## 4. Hasil dan Analisis
| Model | Akurasi | Precision | Recall | F1-Score | Waktu Latih (dtk) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Random Forest (Baseline) | 73.28% | 73.16% | 73.96% | 73.56% | 1.84 |
| Random Forest (Tuned) | 73.40% | 73.55% | 73.50% | 73.53% | 31.72 |
| FNN (Keras) | 73.36% | 74.05% | 72.34% | 73.18% | 7.03 |

**Analisis Singkat:**
- **Perbandingan Performa:** Ketiga model memberikan performa yang sangat berdekatan di kisaran **73%**. **Random Forest (Tuned)** unggul tipis pada **Akurasi (73.40%)**, **Random Forest (Baseline)** unggul tipis pada **F1-Score (73.56%)** dan **Recall (73.96%)** dengan waktu latih tercepat (**1.84 detik**), sedangkan **FNN (Keras)** meraih **Precision tertinggi (74.05%)**.
- **Fitur Paling Berpengaruh:** Tiga fitur teratas yang paling menentukan prediksi adalah `Quantity (liters/kg)` (**53.25%**), `Total Value` (**26.55%**), dan `Price per Unit` (**4.72%**).

## 5. Tautan Demo Langsung
- **Aplikasi Web (Streamlit Community Cloud):** https://dairysense-ai-uydsnenyrbjmsbuhurfgcb.streamlit.app