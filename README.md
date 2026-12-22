# 🥛 DairySense AI — Klasifikasi Tingkat Penjualan Produk Susu Peternakan

**DairySense AI** adalah aplikasi web berbasis *Machine Learning* (**Random Forest**) dan *Deep Learning* (**Feedforward Neural Network / FNN**) data tabular untuk mengklasifikasikan tingkat penjualan produk susu peternakan—**Rendah** dan **Tinggi**—berdasarkan karakteristik produksi, skala peternakan, harga, dan kondisi penyimpanan.

- 🔗 **Aplikasi Web:** [dairysense-ai-uydsnenyrbjmsbuhurfgcb.streamlit.app](https://dairysense-ai-uydsnenyrbjmsbuhurfgcb.streamlit.app)
- 📊 **Dataset Kaggle:** [shrutithakur13/dairy-sales-and-inventory-data](https://www.kaggle.com/datasets/shrutithakur13/dairy-sales-and-inventory-data)

---

## 📌 Latar Belakang
Pengelolaan stok dan distribusi produk susu peternakan membutuhkan estimasi tingkat penjualan yang akurat agar risiko kelebihan stok atau kekurangan pasokan dapat ditekan. Proyek ini membandingkan performa algoritma *ensemble* **Random Forest** (*Baseline* dan *Tuned* via `RandomizedSearchCV`) dengan jaringan saraf tiruan **Feedforward Neural Network (FNN)** berbasis Keras/TensorFlow untuk membangun sistem prediksi penjualan berbasis web yang interaktif, ringan, dan bebas *data leakage*.

---

## 📊 Sumber & Pembagian Dataset
- **Dataset Utama:** *Country Delight Dairy Sales & Inventory Dataset* (Kaggle) oleh `shrutithakur13` (`Country Delight Diary Sales and Inventory Dataset.csv`).
- **Karakteristik Data:** `122.983` baris, `23` kolom mentah (`0` duplikat). Setelah pembersihan dan penghapusan fitur bocor, tersisa `122.983` baris dan `15` kolom (`14` fitur input aktif + `1` target).
- **Target Klasifikasi (2 Kelas dari `Quantity Sold (liters/kg)` menggunakan median data latih `191,13`):**
  - **Rendah** (`< 191,13`): `49.193` data latih (`50,00%`)
  - **Tinggi** (`>= 191,13`): `49.193` data latih (`50,00%`)
- **Pencegahan Data Leakage:** Kolom ID, tanggal mentah, serta seluruh variabel turunan langsung transaksi (`Product ID`, `Date`, `Production Date`, `Expiration Date`, `Approx. Total Revenue(INR)`, `Price per Unit (sold)`, `Quantity in Stock (liters/kg)`, `Reorder Quantity (liters/kg)`) dibuang sebelum proses pelatihan.
- **Pembagian Data (80:20):**
  - **Data Latih (Train):** `98.386` data
  - **Data Uji (Test):** `24.597` data

---

## 🧠 Arsitektur Model & Hasil Evaluasi
1. **Random Forest (Baseline):** Model *bagging* berbasis pohon keputusan dengan konfigurasi standar sebagai pembanding awal.
2. **Random Forest (Tuned):** Hasil optimasi *hyperparameter* dengan `RandomizedSearchCV` (`n_estimators=100`, `max_depth=14`, `min_samples_split=10`, `min_samples_leaf=5`; ukuran model `6,99 MB`).
3. **Feedforward Neural Network (FNN):** Arsitektur *deep learning* (Dense 64 + Dropout → Dense 32 + Dropout → Sigmoid) menggunakan `StandardScaler` dan `EarlyStopping` (berhenti di `10` *epoch*; ukuran model `0,10 MB`).

### Perbandingan Metrik (Data Uji: 24.597 Sampel)

| Model | Test Accuracy | Precision | Recall | F1-Score | Waktu Latih (dtk) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Baseline)** | 73,28% | 73,16% | 73,96% | 73,56% | 1,84 |
| **Random Forest (Tuned)** | **73,40%** | 73,55% | 73,50% | 73,53% | 31,72 |
| **FNN (Keras)** | 73,36% | **74,05%** | 72,34% | 73,18% | 7,03 |

**Analisis Singkat:** Pada klasifikasi biner seimbang (`50% / 50%`), tebakan acak hanya bernilai `50,00%`, sehingga ketiga model mencapai performa yang konsisten di kisaran **73%** tanpa *data leakage*. **Random Forest (Tuned)** mencatat akurasi tertinggi (`73,40%`), **Random Forest (Baseline)** unggul pada **F1-Score (`73,56%`)** dan **Recall (`73,96%`)** dengan waktu latih tercepat (`1,84 detik`), sedangkan **FNN (Keras)** meraih **Precision tertinggi (`74,05%`)** dengan ukuran file yang sangat ringan (`0,10 MB` vs `6,99 MB`).

**Top 5 Fitur Paling Berpengaruh:**
1. `Quantity (liters/kg)` (`53,25%`)
2. `Total Value` (`26,55%`)
3. `Price per Unit` (`4,72%`)
4. `Total Land Area (acres)` (`2,19%`)
5. `Number of Cows` (`1,99%`)

---

## ✨ Fitur Aplikasi
- **Prediksi Tingkat Penjualan:** Form input interaktif untuk fitur produksi, harga, skala peternakan, dan penyimpanan, lengkap dengan hasil kelas (**Rendah / Tinggi**), probabilitas tiap model, serta simulasi *Soft Voting Ensemble*.
- **Evaluasi & Perbandingan Model:** Menampilkan tabel metrik *Random Forest (Baseline)*, *Random Forest (Tuned)*, dan *FNN (Keras)*, beserta grafik evaluasi dan *Feature Importance*.
- **Dwibahasa & Mode Tema:** Mendukung antarmuka Bahasa Indonesia / Inggris serta *switch* **Light/Dark Mode**.
- **Riwayat & Ekspor Data:** Menyimpan riwayat simulasi prediksi dan mendukung unduhan hasil ke format **CSV**.

---

## 📂 Struktur Repositori
```text
Dairysense-AI/
├── .streamlit/
│   └── config.toml            # Konfigurasi tema kustom Streamlit
├── assets/                    # Grafik aset & visualisasi evaluasi
├── models/
│   ├── metrics.json           # Ringkasan metrik evaluasi & feature importance
│   └── ...                    # Artefak model Random Forest, FNN, & scaler
├── app.py                     # Aplikasi utama dashboard Streamlit
├── cek_data.py                # Skrip validasi dan eksplorasi awal dataset
├── train_pipeline.py          # Skrip preprocessing, training, dan evaluasi model
├── pdm.lock
├── pyproject.toml
├── requirements.txt           # Daftar dependensi untuk Streamlit Cloud
├── .gitignore
└── README.md                  # Dokumentasi proyek
```
*(Catatan: Dataset mentah di folder `data/` dan environment lokal `.venv/` diabaikan melalui `.gitignore` agar repositori tetap ringan.)*

---

## 🚀 Cara Menjalankan Secara Lokal
1. Clone repositori:
   ```bash
   git clone [https://github.com/langgg111/Dairysense-AI.git](https://github.com/langgg111/Dairysense-AI.git)
   cd Dairysense-AI
   ```
2. Install dependensi menggunakan **PDM** (Python 3.12):
   ```bash
   pdm install
   ```
   *(Alternatif tanpa PDM: buat virtual environment Python 3.12 lalu jalankan `pip install -r requirements.txt`.)*
3. Jalankan aplikasi Streamlit:
   ```bash
   pdm run streamlit run app.py
   ```
   *(Jika memakai pip/venv tanpa PDM, jalankan `streamlit run app.py`.)*

---

## 👤 Pengembang
- **Galang** *(Galang kangin 202510370110232)*
- **Repositori:** [github.com/langgg111/Dairysense-AI](https://github.com/langgg111/Dairysense-AI)