# DairySense AI: Klasifikasi Tingkat Penjualan Produk Susu Peternakan

## 1. Deskripsi Proyek
Proyek ini bertujuan memprediksi kategori tingkat penjualan produk susu peternakan (**Rendah / Low** atau **Tinggi / High**) menggunakan *Machine Learning* (**Random Forest**) dan *Deep Learning* (**Feedforward Neural Network / FNN**). Aplikasi web dibangun dengan **Streamlit** dengan antarmuka responsif, fitur **Light/Dark Mode**, simulasi *Soft Voting Ensemble*, dan ekspor hasil prediksi ke CSV.

- **Jenis Data:** Data Tabel (Tabular)
- **Sumber Dataset:** Country Delight Dairy Sales & Inventory Dataset (Kaggle) — https://www.kaggle.com/datasets/shrutithakur13/dairy-sales-and-inventory-data
- **Target Kelas:** `Quantity Sold (liters/kg)` yang dibagi menjadi 2 kelas berdasarkan median data latih.
- **Pencegahan Data Leakage:** Kolom ID, tanggal mentah, serta fitur turunan langsung transaksi (`Approx. Total Revenue(INR)`, `Price per Unit (sold)`, `Quantity in Stock (liters/kg)`, `Reorder Quantity (liters/kg)`) dibuang sebelum pelatihan.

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
- **Random Forest Classifier:** model *ensemble* berbasis *bagging* yang dibandingkan versi *Baseline* dan *Tuned* (`RandomizedSearchCV`).
- **Feedforward Neural Network (FNN):** model *deep learning* (Dense 64 + Dropout 0.3 → Dense 32 + Dropout 0.2 → Sigmoid) menggunakan `StandardScaler` dan `EarlyStopping`.
- **Simulasi Soft Voting Ensemble:** rata-rata probabilitas prediksi Random Forest (Tuned) dan FNN pada antarmuka web.

## 4. Hasil dan Analisis
| Model | Akurasi | Precision | Recall | F1-Score | Waktu Latih (dtk) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Random Forest (Baseline) | ...% | ...% | ...% | ...% | ... |
| Random Forest (Tuned) | ...% | ...% | ...% | ...% | ... |
| FNN (Keras) | 73.36% | 74.05% | 72.34% | 73.18% | 7.03 |

*(Ganti tanda `...` pada Random Forest Baseline & Tuned dengan angka dari file `models/metrics.json`.)*

## 5. Tautan Demo Langsung
- **Aplikasi Web (Streamlit Community Cloud):** https://dairysense-ai-uydsnenyrbjmsbuhurfgcb.streamlit.app