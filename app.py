import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from tensorflow import keras

MODELS_DIR = Path("models")
ASSETS_DIR = Path("assets")

st.set_page_config(
    page_title="DairySense AI - Klasifikasi Penjualan Produk Susu",
    page_icon="🥛",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------
# SWITCH TEMA: LIGHT / DARK MODE
# ------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🥛 DairySense AI")
    dark_mode = st.toggle("🌙 Mode Gelap (Dark Mode)", value=False, key="dark_mode")
    st.caption("Tampilan aktif: **Dark Mode**" if dark_mode else "Tampilan aktif: **Light Mode**")
    st.divider()

if dark_mode:
    THEME = {
        "bg": "#0B1220",
        "sidebar_bg": "#111A2C",
        "card_bg": "#152036",
        "input_bg": "#0F172A",
        "hover_bg": "#1E3347",
        "text": "#E6EEF5",
        "muted": "#9BB0C4",
        "border": "#26364D",
        "accent": "#2DD4BF",
        "hero_grad": "linear-gradient(135deg, #0A2538 0%, #0D5954 60%, #117A70 100%)",
        "hero_shadow": "rgba(0, 0, 0, 0.45)",
        "card_shadow": "rgba(0, 0, 0, 0.30)",
        "kpi_val": "#5EEAD4",
        "pred_high_bg": "#0C2A24",
        "pred_high_border": "#10B981",
        "pred_high_text": "#34D399",
        "pred_low_bg": "#2E220D",
        "pred_low_border": "#F59E0B",
        "pred_low_text": "#FBBF24",
        "btn_sec_bg": "#1B2942",
        "btn_sec_text": "#E6EEF5",
        "btn_pri_bg": "#0F766E",
        "btn_pri_hover": "#14B8A6",
        "rec_bg": "#152036",
        "code_bg": "#1E2E46",
        "alert_bg": "#13293D",
    }
else:
    THEME = {
        "bg": "#F3F7FA",
        "sidebar_bg": "#FFFFFF",
        "card_bg": "#FFFFFF",
        "input_bg": "#FFFFFF",
        "hover_bg": "#E6F4F1",
        "text": "#102A3A",
        "muted": "#526B7A",
        "border": "#DCE7EF",
        "accent": "#0F766E",
        "hero_grad": "linear-gradient(135deg, #0F3D56 0%, #0F766E 65%, #14B8A6 100%)",
        "hero_shadow": "rgba(15, 61, 86, 0.16)",
        "card_shadow": "rgba(16, 42, 58, 0.05)",
        "kpi_val": "#0F3D56",
        "pred_high_bg": "#F0FDF8",
        "pred_high_border": "#059669",
        "pred_high_text": "#047857",
        "pred_low_bg": "#FFFBEB",
        "pred_low_border": "#D97706",
        "pred_low_text": "#B45309",
        "btn_sec_bg": "#FFFFFF",
        "btn_sec_text": "#102A3A",
        "btn_pri_bg": "#0F766E",
        "btn_pri_hover": "#0D625B",
        "rec_bg": "#FFFFFF",
        "code_bg": "#E8F0F5",
        "alert_bg": "#EAF4F8",
    }

CSS_TEMPLATE = """
<style>
.stApp, [data-testid="stAppViewContainer"] {
    background-color: __BG__ !important;
    color: __TEXT__ !important;
}
[data-testid="stHeader"] {
    background-color: __BG__ !important;
}
[data-testid="stSidebar"], [data-testid="stSidebar"] > div:first-child {
    background-color: __SIDEBAR_BG__ !important;
    border-right: 1px solid __BORDER__ !important;
}
.stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp p, .stApp li, .stApp label,
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3, [data-testid="stSidebar"] p,
[data-testid="stSidebar"] li, [data-testid="stWidgetLabel"] p {
    color: __TEXT__;
}
[data-testid="stCaptionContainer"] p, .stCaption {
    color: __MUTED__ !important;
}
.stApp code, [data-testid="stSidebar"] code {
    background-color: __CODE_BG__ !important;
    color: __ACCENT__ !important;
    padding: 0.12rem 0.35rem;
    border-radius: 5px;
}
hr {
    border-color: __BORDER__ !important;
}
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 1180px;
}
.hero-card {
    background: __HERO_GRAD__;
    color: #FFFFFF !important;
    padding: 1.75rem 2rem;
    border-radius: 18px;
    margin-bottom: 1.25rem;
    box-shadow: 0 10px 26px __HERO_SHADOW__;
}
.hero-card h1 {
    color: #FFFFFF !important;
    font-size: 1.85rem;
    margin: 0.35rem 0 0.45rem 0;
    line-height: 1.25;
}
.hero-card p {
    color: #E6F7F5 !important;
    font-size: 0.98rem;
    margin: 0;
    max-width: 820px;
}
.hero-badge {
    display: inline-block;
    background: rgba(255, 255, 255, 0.18);
    border: 1px solid rgba(255, 255, 255, 0.32);
    color: #FFFFFF !important;
    padding: 0.2rem 0.7rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    margin-right: 0.4rem;
    margin-bottom: 0.3rem;
}
.kpi-card {
    background: __CARD_BG__;
    border: 1px solid __BORDER__;
    border-radius: 14px;
    padding: 1rem 1.15rem;
    box-shadow: 0 4px 12px __CARD_SHADOW__;
    margin-bottom: 0.75rem;
    height: 100%;
}
.kpi-label {
    font-size: 0.78rem;
    color: __MUTED__;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    margin-bottom: 0.25rem;
}
.kpi-value {
    font-size: 1.38rem;
    color: __KPI_VAL__;
    font-weight: 700;
    line-height: 1.2;
}
.kpi-sub {
    font-size: 0.8rem;
    color: __MUTED__;
    margin-top: 0.25rem;
}
.pred-card {
    background: __CARD_BG__;
    border: 1px solid __BORDER__;
    border-top: 5px solid __ACCENT__;
    border-radius: 14px;
    padding: 1.1rem 1.2rem;
    box-shadow: 0 5px 14px __CARD_SHADOW__;
    margin-bottom: 0.65rem;
}
.pred-high {
    border-top-color: __PRED_HIGH_BORDER__;
    background: __PRED_HIGH_BG__;
}
.pred-low {
    border-top-color: __PRED_LOW_BORDER__;
    background: __PRED_LOW_BG__;
}
.pred-title {
    font-size: 0.86rem;
    font-weight: 700;
    color: __MUTED__;
    margin-bottom: 0.35rem;
}
.pred-label-high {
    font-size: 1.32rem;
    font-weight: 800;
    color: __PRED_HIGH_TEXT__ !important;
}
.pred-label-low {
    font-size: 1.32rem;
    font-weight: 800;
    color: __PRED_LOW_TEXT__ !important;
}
.pred-conf {
    font-size: 0.86rem;
    color: __TEXT__;
    margin-top: 0.2rem;
}
.rec-box {
    background: __REC_BG__;
    color: __TEXT__;
    border-left: 5px solid __ACCENT__;
    border-radius: 10px;
    padding: 0.95rem 1.1rem;
    margin-top: 0.75rem;
    border-top: 1px solid __BORDER__;
    border-right: 1px solid __BORDER__;
    border-bottom: 1px solid __BORDER__;
}
[data-testid="stExpander"] details {
    background-color: __CARD_BG__ !important;
    border: 1px solid __BORDER__ !important;
    border-radius: 12px !important;
}
[data-testid="stExpander"] summary {
    color: __TEXT__ !important;
    background-color: __CARD_BG__ !important;
    border-radius: 12px !important;
}
[data-testid="stExpander"] summary svg {
    fill: __TEXT__ !important;
    color: __TEXT__ !important;
}
[data-baseweb="input"] > div, [data-baseweb="base-input"] {
    background-color: __INPUT_BG__ !important;
    border-color: __BORDER__ !important;
    color: __TEXT__ !important;
}
[data-baseweb="input"] input {
    color: __TEXT__ !important;
    -webkit-text-fill-color: __TEXT__ !important;
}
[data-baseweb="input"] button {
    background-color: __BTN_SEC_BG__ !important;
    color: __TEXT__ !important;
    border-color: __BORDER__ !important;
}
[data-baseweb="input"] button svg {
    fill: __TEXT__ !important;
    color: __TEXT__ !important;
}
[data-baseweb="select"] > div {
    background-color: __INPUT_BG__ !important;
    border-color: __BORDER__ !important;
    color: __TEXT__ !important;
}
[data-baseweb="select"] span, [data-baseweb="select"] div, [data-baseweb="select"] svg {
    color: __TEXT__ !important;
    fill: __TEXT__ !important;
}
[data-baseweb="popover"], [data-baseweb="menu"], ul[role="listbox"] {
    background-color: __CARD_BG__ !important;
    border: 1px solid __BORDER__ !important;
}
li[role="option"] {
    background-color: __CARD_BG__ !important;
    color: __TEXT__ !important;
}
li[role="option"]:hover, li[role="option"][aria-selected="true"] {
    background-color: __HOVER_BG__ !important;
    color: __TEXT__ !important;
}
button[data-baseweb="tab"] p {
    color: __MUTED__ !important;
}
button[data-baseweb="tab"][aria-selected="true"] p {
    color: __ACCENT__ !important;
    font-weight: 700 !important;
}
[data-baseweb="tab-highlight"] {
    background-color: __ACCENT__ !important;
}
[data-testid="stAlert"] {
    background-color: __ALERT_BG__ !important;
    color: __TEXT__ !important;
    border: 1px solid __BORDER__ !important;
}
[data-testid="stImage"] img {
    background: #FFFFFF;
    border-radius: 12px;
    padding: 8px;
    border: 1px solid __BORDER__;
}
.stButton > button, .stDownloadButton > button {
    width: 100%;
    border-radius: 10px;
    font-weight: 600;
    padding: 0.55rem 1rem;
    transition: transform 0.12s ease, box-shadow 0.12s ease;
}
.stButton > button[data-testid="stBaseButton-secondary"],
.stButton > button[kind="secondary"],
.stDownloadButton > button {
    background-color: __BTN_SEC_BG__ !important;
    color: __BTN_SEC_TEXT__ !important;
    border: 1px solid __BORDER__ !important;
}
.stButton > button[data-testid="stBaseButton-secondary"] p,
.stButton > button[kind="secondary"] p,
.stDownloadButton > button p {
    color: __BTN_SEC_TEXT__ !important;
}
.stButton > button[data-testid="stBaseButton-primary"],
.stButton > button[kind="primary"] {
    background-color: __BTN_PRI_BG__ !important;
    color: #FFFFFF !important;
    border: 1px solid __BTN_PRI_BG__ !important;
}
.stButton > button[data-testid="stBaseButton-primary"] p,
.stButton > button[kind="primary"] p {
    color: #FFFFFF !important;
}
.stButton > button[data-testid="stBaseButton-primary"]:hover,
.stButton > button[kind="primary"]:hover {
    background-color: __BTN_PRI_HOVER__ !important;
    border-color: __BTN_PRI_HOVER__ !important;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(15, 118, 110, 0.18);
}
@media (max-width: 768px) {
    .hero-card {
        padding: 1.25rem 1.2rem;
    }
    .hero-card h1 {
        font-size: 1.35rem;
    }
    .hero-card p {
        font-size: 0.88rem;
    }
    .kpi-value {
        font-size: 1.15rem;
    }
    .pred-label-high, .pred-label-low {
        font-size: 1.15rem;
    }
}
</style>
"""

css_final = CSS_TEMPLATE
for key, val in THEME.items():
    css_final = css_final.replace(f"__{key.upper()}__", val)
st.markdown(css_final, unsafe_allow_html=True)

# Gabungan label Bahasa Indonesia + nama asli kolom dataset (Bahasa Inggris)
LABEL_KOLOM = {
    "Location": "Lokasi Peternakan (Location)",
    "Total Land Area (acres)": "Luas Lahan / Total Land Area (acres)",
    "Number of Cows": "Jumlah Sapi (Number of Cows)",
    "Farm Size": "Ukuran Peternakan (Farm Size)",
    "Date": "Tanggal (Date)",
    "Product ID": "ID Produk (Product ID)",
    "Product Name": "Nama Produk (Product Name)",
    "Brand": "Merek (Brand)",
    "Quantity (liters/kg)": "Stok Awal / Quantity (liters/kg)",
    "Price per Unit": "Harga per Unit (Price per Unit)",
    "Total Value": "Total Nilai Stok (Total Value)",
    "Shelf Life (days)": "Masa Simpan / Shelf Life (days)",
    "Storage Condition": "Kondisi Penyimpanan (Storage Condition)",
    "Production Date": "Tanggal Produksi (Production Date)",
    "Expiration Date": "Tanggal Kedaluwarsa (Expiration Date)",
    "Quantity Sold (liters/kg)": "Jumlah Terjual / Quantity Sold (liters/kg)",
    "Price per Unit (sold)": "Harga Jual / Price per Unit (sold)",
    "Approx. Total Revenue(INR)": "Perkiraan Pendapatan / Approx. Total Revenue (INR)",
    "Customer Location": "Lokasi Pelanggan (Customer Location)",
    "Sales Channel": "Saluran Penjualan (Sales Channel)",
    "Quantity in Stock (liters/kg)": "Sisa Stok / Quantity in Stock (liters/kg)",
    "Minimum Stock Threshold (liters/kg)": "Batas Stok Min / Min Stock Threshold (liters/kg)",
    "Reorder Quantity (liters/kg)": "Pesan Ulang / Reorder Quantity (liters/kg)",
}

# Nilai dropdown gabungan Indo + Inggris (nama merek & wilayah tetap asli)
LABEL_NILAI = {
    "Small": "Kecil (Small)",
    "Medium": "Sedang (Medium)",
    "Large": "Besar (Large)",
    "Retail": "Eceran (Retail)",
    "Wholesale": "Grosir (Wholesale)",
    "Online": "Daring (Online)",
    "Refrigerated": "Dingin / Kulkas (Refrigerated)",
    "Frozen": "Beku (Frozen)",
    "Ambient": "Suhu Ruang (Ambient)",
    "Poly Pack": "Kemasan Plastik (Poly Pack)",
    "Tetra Pack": "Kemasan Tetra (Tetra Pack)",
    "Milk": "Susu (Milk)",
    "Curd": "Susu Fermentasi (Curd)",
    "Yogurt": "Yogurt",
    "Cheese": "Keju (Cheese)",
    "Butter": "Mentega (Butter)",
    "Ghee": "Minyak Samin (Ghee)",
    "Ice Cream": "Es Krim (Ice Cream)",
    "Paneer": "Keju Paneer (Paneer)",
    "Buttermilk": "Buttermilk",
    "Lassi": "Lassi",
}

LABEL_PARAM_RF = {
    "model__n_estimators": "Jumlah Pohon (n_estimators)",
    "model__max_depth": "Kedalaman Maksimal (max_depth)",
    "model__min_samples_split": "Min. Split Cabang (min_samples_split)",
    "model__min_samples_leaf": "Min. Sampel Daun (min_samples_leaf)",
}


def label_kolom(nama_kolom: str) -> str:
    return LABEL_KOLOM.get(nama_kolom, nama_kolom)


def label_fitur_ohe(nama_fitur: str) -> str:
    if nama_fitur in LABEL_KOLOM:
        return LABEL_KOLOM[nama_fitur]
    for kolom, label in sorted(LABEL_KOLOM.items(), key=lambda x: len(x[0]), reverse=True):
        awalan = f"{kolom}_"
        if nama_fitur.startswith(awalan):
            nilai = nama_fitur[len(awalan):]
            nilai_tampil = LABEL_NILAI.get(nilai.strip(), nilai)
            return f"{label} — {nilai_tampil}"
    return nama_fitur


def render_kpi(label: str, value: str, sub: str = ""):
    sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>{sub_html}</div>',
        unsafe_allow_html=True,
    )


def render_pred_card(title: str, label_id: str, label_en: str, conf: float):
    is_high = label_id == "Tinggi"
    card_cls = "pred-high" if is_high else "pred-low"
    lbl_cls = "pred-label-high" if is_high else "pred-label-low"
    icon = "📈" if is_high else "📉"
    st.markdown(
        f'<div class="pred-card {card_cls}">'
        f'<div class="pred-title">{title}</div>'
        f'<div class="{lbl_cls}">{icon} {label_id} ({label_en})</div>'
        f'<div class="pred-conf">Confidence: <b>{conf*100:.1f}%</b></div>'
        f"</div>",
        unsafe_allow_html=True,
    )


# Pastikan seluruh file hasil training sudah tersedia
file_wajib = [
    MODELS_DIR / "rf_model.joblib",
    MODELS_DIR / "fnn_model.keras",
    MODELS_DIR / "fnn_preprocessor.joblib",
    MODELS_DIR / "metrics.json",
    MODELS_DIR / "feature_schema.json",
]
file_kurang = [str(p) for p in file_wajib if not p.exists()]
if file_kurang:
    st.error(
        "File model belum lengkap. Jalankan `python train_pipeline.py` terlebih dahulu.\n\n"
        f"File yang belum ada (missing): {', '.join(file_kurang)}"
    )
    st.stop()


@st.cache_resource
def load_models():
    rf = joblib.load(MODELS_DIR / "rf_model.joblib")
    fnn = keras.models.load_model(MODELS_DIR / "fnn_model.keras")
    fnn_prep = joblib.load(MODELS_DIR / "fnn_preprocessor.joblib")
    return rf, fnn, fnn_prep


@st.cache_data
def load_metadata():
    with open(MODELS_DIR / "metrics.json", encoding="utf-8") as f:
        metrics = json.load(f)
    with open(MODELS_DIR / "feature_schema.json", encoding="utf-8") as f:
        schema = json.load(f)
    return metrics, schema


def clamp_value(val, info):
    if info["is_int"]:
        lo = int(np.floor(info["min"]))
        hi = int(np.ceil(info["max"]))
        return int(min(max(int(round(val)), lo), hi))
    lo = float(info["min"])
    hi = float(info["max"])
    return float(min(max(float(val), lo), hi))


rf_model, fnn_model, fnn_preprocessor = load_models()
metrics, schema = load_metadata()
m = metrics["models"]

daftar_skor = [
    ("RF Baseline", m["rf_baseline"]["accuracy"], m["rf_baseline"]["f1"]),
    ("RF Tuned", m["rf_tuned"]["accuracy"], m["rf_tuned"]["f1"]),
    ("FNN (Keras)", m["fnn"]["accuracy"], m["fnn"]["f1"]),
]
model_terbaik_nama, model_terbaik_acc, model_terbaik_f1 = max(daftar_skor, key=lambda x: x[2])
delta_rf_f1 = (m["rf_tuned"]["f1"] - m["rf_baseline"]["f1"]) * 100

for col in schema["all_cols"]:
    key = f"inp_{col}"
    info = schema["fields"][col]
    if info["type"] == "numeric":
        if key not in st.session_state:
            st.session_state[key] = clamp_value(info["median"], info)
    else:
        if key not in st.session_state or st.session_state[key] not in info["options"]:
            st.session_state[key] = (
                info["default"] if info["default"] in info["options"] else info["options"][0]
            )

if "riwayat_prediksi" not in st.session_state:
    st.session_state["riwayat_prediksi"] = []
if "last_pred_csv" not in st.session_state:
    st.session_state["last_pred_csv"] = None


def apply_preset(label: str):
    preset_vals = schema["presets"][label]
    for col, val in preset_vals.items():
        info = schema["fields"][col]
        if info["type"] == "numeric":
            st.session_state[f"inp_{col}"] = clamp_value(val, info)
        elif val in info["options"]:
            st.session_state[f"inp_{col}"] = val


def reset_ke_median():
    for col in schema["all_cols"]:
        info = schema["fields"][col]
        if info["type"] == "numeric":
            st.session_state[f"inp_{col}"] = clamp_value(info["median"], info)
        else:
            st.session_state[f"inp_{col}"] = (
                info["default"] if info["default"] in info["options"] else info["options"][0]
            )


def render_field(col: str):
    info = schema["fields"][col]
    label_tampil = label_kolom(col)
    if info["type"] == "numeric":
        if info["is_int"]:
            return st.number_input(
                label_tampil,
                min_value=int(np.floor(info["min"])),
                max_value=int(np.ceil(info["max"])),
                step=1,
                key=f"inp_{col}",
            )
        lo = float(info["min"])
        hi = float(info["max"])
        step = float(max(round((hi - lo) / 100, 2), 0.01))
        return st.number_input(
            label_tampil,
            min_value=lo,
            max_value=hi,
            step=step,
            key=f"inp_{col}",
        )
    return st.selectbox(
        label_tampil,
        options=info["options"],
        format_func=lambda v: LABEL_NILAI.get(str(v).strip(), str(v)),
        key=f"inp_{col}",
    )


# ------------------------------------------------------------------
# SIDEBAR RINGKASAN PROYEK
# ------------------------------------------------------------------
with st.sidebar:
    st.caption("Tema: **Farm — Data Tabel** (Ujian Akhir Pembelajaran Mesin)")
    st.markdown(f"**Model Terbaik (F1-Score):** `{model_terbaik_nama}`")
    st.markdown(f"**Skor F1 / Akurasi:** `{model_terbaik_f1*100:.2f}%` / `{model_terbaik_acc*100:.2f}%`")
    st.markdown(f"**Total Data Bersih:** `{metrics['clean_shape'][0]:,}` baris")
    st.markdown(f"**Fitur Input Aktif:** `{metrics['num_features']}` fitur")
    st.divider()
   
    st.divider()
    st.caption("Sumber: Country Delight Dairy Sales & Inventory Dataset (Kaggle)")

# ------------------------------------------------------------------
# HERO BANNER & KPI RINGKAS
# ------------------------------------------------------------------
st.markdown(
    """
<div class="hero-card">
<span class="hero-badge">🥛 Smart Dairy Analytics</span>
<span class="hero-badge">Tabular Data</span>
<span class="hero-badge">Random Forest vs FNN</span>
<h1>DairySense AI: Klasifikasi Tingkat Penjualan Produk Susu</h1>
<p>Memprediksi kategori penjualan produk susu peternakan (<b>Rendah / Low</b> vs <b>Tinggi / High</b>)
dengan perbandingan dua model utama plus simulasi <i>Soft Voting Ensemble</i>.</p>
</div>
""",
    unsafe_allow_html=True,
)

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi("Data Bersih", f"{metrics['clean_shape'][0]:,}", f"{metrics['num_features']} fitur input aktif")
with k2:
    render_kpi("Model Terbaik", model_terbaik_nama, f"F1-Score {model_terbaik_f1*100:.2f}%")
with k3:
    render_kpi("Efek Tuning RF", f"{delta_rf_f1:+.2f}%", "Selisih F1 Tuned vs Baseline")
with k4:
    total_mb = metrics["model_sizes_mb"]["rf_tuned_mb"] + metrics["model_sizes_mb"]["fnn_mb"]
    render_kpi(
        "Ukuran Model",
        f"{total_mb:.2f} MB",
        f"RF {metrics['model_sizes_mb']['rf_tuned_mb']} MB + FNN {metrics['model_sizes_mb']['fnn_mb']} MB",
    )

st.write("")

tab1, tab2, tab3 = st.tabs([
    "🔮 Simulasi Prediksi (Prediction)",
    "📊 Perbandingan Model (Evaluation)",
    "🔍 Faktor Penentu & Info Data (Insights)",
])

# ------------------------------------------------------------------
# TAB 1: SIMULASI PREDIKSI
# ------------------------------------------------------------------
with tab1:
    st.subheader("Simulasi Prediksi Penjualan (Sales Prediction)")
    st.write(
        "Ubah parameter di bawah ini atau pilih tombol **preset** untuk langsung mencoba "
        "contoh profil penjualan **Rendah (Low)** maupun **Tinggi (High)**."
    )

    pcol1, pcol2, pcol3 = st.columns(3)
    pcol1.button("📈 Isi Preset: Tinggi (High)", on_click=apply_preset, args=("Tinggi",))
    pcol2.button("📉 Isi Preset: Rendah (Low)", on_click=apply_preset, args=("Rendah",))
    pcol3.button("↺ Reset ke Median", on_click=reset_ke_median)

    grup_farm = [
        c for c in ["Location", "Farm Size", "Total Land Area (acres)", "Number of Cows", "Customer Location"]
        if c in schema["all_cols"]
    ]
    grup_produk = [
        c for c in [
            "Product Name",
            "Brand",
            "Quantity (liters/kg)",
            "Price per Unit",
            "Total Value",
            "Shelf Life (days)",
            "Storage Condition",
            "Sales Channel",
            "Minimum Stock Threshold (liters/kg)",
        ]
        if c in schema["all_cols"]
    ]
    grup_sisa = [c for c in schema["all_cols"] if c not in grup_farm and c not in grup_produk]

    input_data = {}

    if grup_farm:
        with st.expander("🏡 Profil Peternakan & Lokasi (Farm & Location)", expanded=True):
            cols_farm = st.columns(2)
            for idx, col in enumerate(grup_farm):
                with cols_farm[idx % 2]:
                    input_data[col] = render_field(col)

    if grup_produk:
        with st.expander("📦 Spesifikasi Produk, Harga & Stok Awal (Product & Stock)", expanded=True):
            cols_prod = st.columns(2)
            for idx, col in enumerate(grup_produk):
                with cols_prod[idx % 2]:
                    input_data[col] = render_field(col)

    if grup_sisa:
        with st.expander("🧩 Parameter Tambahan (Additional Features)", expanded=True):
            cols_sisa = st.columns(2)
            for idx, col in enumerate(grup_sisa):
                with cols_sisa[idx % 2]:
                    input_data[col] = render_field(col)

    st.caption(
        "Catatan: pada dataset ini nilai **Total Value** tidak selalu persis sama dengan "
        "*Quantity × Price per Unit*, sehingga kolom ini dibiarkan fleksibel agar tetap "
        "sesuai dengan pola data aslinya."
    )

    if st.button("🚀 Prediksi Sekarang (Predict)", type="primary"):
        input_df = pd.DataFrame([input_data])[schema["all_cols"]]

        for c in schema["categorical_cols"]:
            input_df[c] = pd.Series(
                [np.nan if pd.isna(v) else str(v) for v in input_df[c]],
                index=input_df.index,
                dtype=object,
            )

        prob_rf = float(np.clip(rf_model.predict_proba(input_df)[0][1], 0.0, 1.0))
        pred_rf = "Tinggi" if prob_rf >= 0.5 else "Rendah"
        pred_rf_en = "High" if pred_rf == "Tinggi" else "Low"
        conf_rf = prob_rf if pred_rf == "Tinggi" else 1.0 - prob_rf

        X_in_fnn = fnn_preprocessor.transform(input_df).astype(np.float32)
        prob_fnn = float(np.clip(fnn_model.predict(X_in_fnn, verbose=0)[0][0], 0.0, 1.0))
        pred_fnn = "Tinggi" if prob_fnn >= 0.5 else "Rendah"
        pred_fnn_en = "High" if pred_fnn == "Tinggi" else "Low"
        conf_fnn = prob_fnn if pred_fnn == "Tinggi" else 1.0 - prob_fnn

        prob_ens = float(np.clip(0.5 * prob_rf + 0.5 * prob_fnn, 0.0, 1.0))
        pred_ens = "Tinggi" if prob_ens >= 0.5 else "Rendah"
        pred_ens_en = "High" if pred_ens == "Tinggi" else "Low"
        conf_ens = prob_ens if pred_ens == "Tinggi" else 1.0 - prob_ens

        st.subheader("Hasil Prediksi Berdampingan (Side-by-Side)")
        r1, r2, r3 = st.columns(3)
        with r1:
            render_pred_card("Random Forest (Tuned)", pred_rf, pred_rf_en, conf_rf)
            st.progress(prob_rf, text=f"Peluang Tinggi (High): {prob_rf*100:.1f}%")
        with r2:
            render_pred_card("FNN (Keras)", pred_fnn, pred_fnn_en, conf_fnn)
            st.progress(prob_fnn, text=f"Peluang Tinggi (High): {prob_fnn*100:.1f}%")
        with r3:
            render_pred_card("Ensemble (Soft Voting RF+FNN)", pred_ens, pred_ens_en, conf_ens)
            st.progress(prob_ens, text=f"Peluang Tinggi (High): {prob_ens*100:.1f}%")

        st.caption(
            "Catatan: *Soft Voting Ensemble* merata-ratakan probabilitas RF dan FNN "
            "sebagai fitur simulasi gabungan; skor evaluasinya pada data uji belum "
            "dihitung di `train_pipeline.py`."
        )

        prob_chart_df = pd.DataFrame({
            "Model": ["Random Forest (Tuned)", "FNN (Keras)", "Ensemble (Soft Voting)"],
            "Rendah (Low) %": [
                round((1 - prob_rf) * 100, 1),
                round((1 - prob_fnn) * 100, 1),
                round((1 - prob_ens) * 100, 1),
            ],
            "Tinggi (High) %": [
                round(prob_rf * 100, 1),
                round(prob_fnn * 100, 1),
                round(prob_ens * 100, 1),
            ],
        }).set_index("Model")
        st.bar_chart(prob_chart_df, color=["#D97706", "#059669"], height=260)

        if pred_rf != pred_fnn:
            st.info(
                "RF dan FNN memberi hasil berbeda — artinya kondisi input berada dekat "
                "batas ambang (*threshold*) antara kategori **Rendah (Low)** dan **Tinggi (High)**."
            )

        if pred_ens == "Rendah":
            teks_rek = (
                "<b>Rekomendasi Awal:</b> pertimbangkan penyesuaian stok awal (<i>Quantity</i>), "
                "evaluasi harga (<i>Price per Unit</i>), saluran penjualan (<i>Sales Channel</i>), "
                "atau wilayah pemasaran berdasarkan faktor teratas di tab <i>Faktor Penentu & Info Data</i>."
            )
        else:
            teks_rek = (
                "<b>Rekomendasi Awal:</b> kombinasi stok, harga, dan profil peternakan mendukung "
                "penjualan <b>Tinggi (High)</b>. Pastikan kapasitas penyimpanan dingin dan jalur "
                "distribusi siap menjaga kesegaran sesuai masa simpan (<i>Shelf Life</i>)."
            )
        st.markdown(f'<div class="rec-box">{teks_rek}</div>', unsafe_allow_html=True)

        hasil_baris = {
            "Waktu": datetime.now().strftime("%H:%M:%S"),
            "Produk": str(input_data.get("Product Name", "-")),
            "Stok Awal": input_data.get("Quantity (liters/kg)", "-"),
            "Harga/Unit": input_data.get("Price per Unit", "-"),
            "Total Value": input_data.get("Total Value", "-"),
            "RF (Tuned)": f"{pred_rf} ({conf_rf*100:.1f}%)",
            "FNN (Keras)": f"{pred_fnn} ({conf_fnn*100:.1f}%)",
            "Ensemble": f"{pred_ens} ({conf_ens*100:.1f}%)",
        }
        st.session_state["riwayat_prediksi"].insert(0, hasil_baris)
        st.session_state["riwayat_prediksi"] = st.session_state["riwayat_prediksi"][:10]

        export_row = dict(input_data)
        export_row.update({
            "RF_Prediksi": pred_rf,
            "RF_Prob_Tinggi": round(prob_rf, 4),
            "FNN_Prediksi": pred_fnn,
            "FNN_Prob_Tinggi": round(prob_fnn, 4),
            "Ensemble_Prediksi": pred_ens,
            "Ensemble_Prob_Tinggi": round(prob_ens, 4),
        })
        st.session_state["last_pred_csv"] = pd.DataFrame([export_row]).to_csv(index=False).encode("utf-8")

    if st.session_state["last_pred_csv"] is not None:
        st.write("")
        st.download_button(
            "⬇️ Unduh Hasil Prediksi Terakhir (CSV)",
            data=st.session_state["last_pred_csv"],
            file_name="hasil_prediksi_dairysense.csv",
            mime="text/csv",
        )

    if st.session_state["riwayat_prediksi"]:
        st.divider()
        hc1, hc2 = st.columns([3, 1])
        hc1.markdown("#### 🕒 Riwayat Simulasi Terakhir (Maks. 10 Percobaan)")
        if hc2.button("Hapus Riwayat"):
            st.session_state["riwayat_prediksi"] = []
            st.rerun()
        st.dataframe(pd.DataFrame(st.session_state["riwayat_prediksi"]), hide_index=True)

# ------------------------------------------------------------------
# TAB 2: PERBANDINGAN MODEL
# ------------------------------------------------------------------
with tab2:
    st.subheader("Evaluasi & Perbandingan Model (Data Uji / Test Set 20%)")

    tabel_evaluasi = pd.DataFrame([
        {
            "Model": "Random Forest (Baseline)",
            "Accuracy": f"{m['rf_baseline']['accuracy']*100:.2f}%",
            "Precision": f"{m['rf_baseline']['precision']*100:.2f}%",
            "Recall": f"{m['rf_baseline']['recall']*100:.2f}%",
            "F1-Score": f"{m['rf_baseline']['f1']*100:.2f}%",
            "Waktu Latih (dtk)": m["rf_baseline"]["train_time_sec"],
        },
        {
            "Model": "Random Forest (Tuned)",
            "Accuracy": f"{m['rf_tuned']['accuracy']*100:.2f}%",
            "Precision": f"{m['rf_tuned']['precision']*100:.2f}%",
            "Recall": f"{m['rf_tuned']['recall']*100:.2f}%",
            "F1-Score": f"{m['rf_tuned']['f1']*100:.2f}%",
            "Waktu Latih (dtk)": m["rf_tuned"]["train_time_sec"],
        },
        {
            "Model": "FNN (Keras)",
            "Accuracy": f"{m['fnn']['accuracy']*100:.2f}%",
            "Precision": f"{m['fnn']['precision']*100:.2f}%",
            "Recall": f"{m['fnn']['recall']*100:.2f}%",
            "F1-Score": f"{m['fnn']['f1']*100:.2f}%",
            "Waktu Latih (dtk)": m["fnn"]["train_time_sec"],
        },
    ])
    st.dataframe(tabel_evaluasi, hide_index=True)

    st.markdown("#### Grafik Interaktif Perbandingan Metrik (%)")
    metrik_chart = pd.DataFrame({
        "Model": ["RF Baseline", "RF Tuned", "FNN (Keras)"],
        "Accuracy": [m["rf_baseline"]["accuracy"] * 100, m["rf_tuned"]["accuracy"] * 100, m["fnn"]["accuracy"] * 100],
        "Precision": [m["rf_baseline"]["precision"] * 100, m["rf_tuned"]["precision"] * 100, m["fnn"]["precision"] * 100],
        "Recall": [m["rf_baseline"]["recall"] * 100, m["rf_tuned"]["recall"] * 100, m["fnn"]["recall"] * 100],
        "F1-Score": [m["rf_baseline"]["f1"] * 100, m["rf_tuned"]["f1"] * 100, m["fnn"]["f1"] * 100],
    }).set_index("Model")
    st.bar_chart(metrik_chart, height=300)

    c_size1, c_size2, c_size3 = st.columns(3)
    with c_size1:
        render_kpi("Ukuran RF (Tuned)", f"{metrics['model_sizes_mb']['rf_tuned_mb']} MB", "Terkompresi joblib")
    with c_size2:
        render_kpi("Ukuran FNN (Keras)", f"{metrics['model_sizes_mb']['fnn_mb']} MB", "Format .keras")
    with c_size3:
        render_kpi("Epoch Berjalan (FNN)", f"{m['fnn']['epochs_trained']} epoch", "EarlyStopping aktif")

    param_terbaik = m["rf_tuned"].get("best_params", {})
    if param_terbaik:
        with st.expander("⚙️ Hyperparameter Terbaik — Random Forest (RandomizedSearchCV)", expanded=True):
            baris_param = [
                {
                    "Parameter": LABEL_PARAM_RF.get(k, k),
                    "Nilai Terbaik (Best Value)": "None (tanpa batas)" if str(v) == "None" else str(v),
                }
                for k, v in param_terbaik.items()
            ]
            st.dataframe(pd.DataFrame(baris_param), hide_index=True)

    g1, g2 = st.columns(2)
    with g1:
        if (ASSETS_DIR / "cm_comparison.png").exists():
            st.image(
                str(ASSETS_DIR / "cm_comparison.png"),
                caption="Confusion Matrix 2×2 pada Data Uji (Test Set)",
            )
            st.caption(
                "Diagonal kiri-atas dan kanan-bawah = prediksi benar (*True Negative* & "
                "*True Positive*); dua kotak lainnya = prediksi salah."
            )
    with g2:
        if (ASSETS_DIR / "fnn_history.png").exists():
            st.image(
                str(ASSETS_DIR / "fnn_history.png"),
                caption="Kurva Loss & Accuracy FNN (Train vs Validation)",
            )
            st.caption(
                "Jika garis *Train* dan *Validation* berdekatan, model stabil dan "
                "tidak mengalami *overfitting* parah."
            )

# ------------------------------------------------------------------
# TAB 3: FAKTOR PENENTU & INFO DATA
# ------------------------------------------------------------------
with tab3:
    st.subheader("10 Faktor Paling Berpengaruh (Top 10 Feature Importance)")

    tabel_faktor = pd.DataFrame(metrics["top_features"]).copy()
    if not tabel_faktor.empty:
        tabel_faktor["Fitur (Feature)"] = tabel_faktor["feature"].apply(label_fitur_ohe)
        tabel_faktor["Pengaruh (%)"] = (tabel_faktor["importance"] * 100).round(2)

        fcol1, fcol2 = st.columns([1.15, 1])
        with fcol1:
            if (ASSETS_DIR / "feature_importance.png").exists():
                st.image(str(ASSETS_DIR / "feature_importance.png"))
        with fcol2:
            st.dataframe(tabel_faktor[["Fitur (Feature)", "Pengaruh (%)"]], hide_index=True)

        st.markdown("#### Visualisasi Interaktif Pengaruh Fitur (%)")
        st.bar_chart(
            tabel_faktor.set_index("Fitur (Feature)")["Pengaruh (%)"],
            color="#0F766E",
            height=290,
        )

    st.divider()
    st.subheader("Ringkasan Dataset & Pencegahan Data Leakage")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi("Baris Bersih", f"{metrics['clean_shape'][0]:,}", "Syarat min. 20.000")
    with c2:
        render_kpi("Kolom Awal", str(metrics["nodup_shape"][1]), "Syarat min. 12 kolom")
    with c3:
        render_kpi("Fitur Input", str(metrics["num_features"]), "Setelah drop leakage")
    with c4:
        render_kpi("Train / Test", f"{metrics['train_size']:,}", f"Uji: {metrics['test_size']:,} baris")

    kolom_dibuang = (
        ", ".join(label_kolom(c) for c in metrics["dropped_cols"])
        if metrics["dropped_cols"]
        else "Tidak ada"
    )
    target_tampil = label_kolom(metrics["target_col"])

    st.markdown(
        f"""
        - **Sumber Dataset:** {metrics['dataset_source']}
        - **Target (`{target_tampil}`):** {metrics['target_note']}
        - **Distribusi Kelas Data Latih (Train):** Rendah = {metrics['class_dist_train']['Rendah']:,} | Tinggi = {metrics['class_dist_train']['Tinggi']:,}
        - **Kolom Dibuang (non-fitur / rawan *data leakage*):** {kolom_dibuang}
        - **Peningkatan Akurasi & Preprocessing:** perbandingan *RF Baseline* vs *RF Tuned* (`RandomizedSearchCV`), `StandardScaler` khusus FNN agar optimasi gradien stabil, `SimpleImputer`, `OneHotEncoder`, serta simulasi *Soft Voting Ensemble*.
        """
    )

    with st.expander("📋 Checklist Poin 4 Modul (Pengembangan AI Web Kreatif)"):
        st.markdown(
            """
            - **4a. Desain UI/UX Menarik & Responsif:** switch **Light / Dark Mode** di sidebar, *hero banner*, kartu KPI, form input terkelompok, kartu prediksi berwarna, grafik interaktif, riwayat simulasi, tombol unduh CSV, serta penyesuaian CSS untuk layar HP/tablet.
            - **4b. Peningkatan Akurasi:** *hyperparameter tuning* Random Forest (`RandomizedSearchCV`), perbandingan model *ensemble* (*bagging* Random Forest & simulasi *Soft Voting* RF+FNN), serta prapemrosesan bebas *data leakage* (*split* di awal, `StandardScaler` khusus FNN, pembuangan fitur bocor).
            """
        )