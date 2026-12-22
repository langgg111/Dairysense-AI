# %% [1] Import Library & Reproducibility
import json
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from tensorflow import keras
from tensorflow.keras import layers

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
tf.keras.utils.set_random_seed(RANDOM_STATE)

# %% [2] KONFIGURASI DATASET (SESUAI HASIL cek_data.py)
DATA_DIR = Path("data")
csv_files = sorted(DATA_DIR.rglob("*.csv"))
if not csv_files:
    raise FileNotFoundError("Tidak ada file .csv di folder data/.")

DATA_PATH = DATA_DIR / "dataset.csv" if (DATA_DIR / "dataset.csv").exists() else csv_files[0]
TARGET_COL = "Quantity Sold (liters/kg)"
DROP_COLS = [
    "Product ID",                    # ID produk (bukan pola umum)
    "Date",                          # tanggal mentah (teks)
    "Production Date",               # tanggal mentah (teks)
    "Expiration Date",               # tanggal mentah (sudah diwakili Shelf Life)
    "Approx. Total Revenue(INR)",    # leakage: turunan dari jumlah terjual x harga
    "Price per Unit (sold)",         # rawan leakage: harga saat transaksi terjual
    "Quantity in Stock (liters/kg)", # leakage: stok awal - jumlah terjual
    "Reorder Quantity (liters/kg)",  # rawan leakage: mengikuti kondisi stok sisa
]
DATASET_SOURCE = (
    "Kaggle - Country Delight Dairy Sales & Inventory Dataset "
    "(https://www.kaggle.com/datasets/shrutithakur13/dairy-sales-and-inventory-data)"
)

MODELS_DIR = Path("models")
ASSETS_DIR = Path("assets")
MODELS_DIR.mkdir(exist_ok=True)
ASSETS_DIR.mkdir(exist_ok=True)

# %% [3] Load Data, Validasi Syarat Modul & Cleaning Awal
print(f"Membaca file: {DATA_PATH}")
df_raw = pd.read_csv(DATA_PATH)
print("Ukuran data mentah (baris, kolom):", df_raw.shape)
print("Jumlah duplikat:", int(df_raw.duplicated().sum()))

if TARGET_COL not in df_raw.columns:
    raise KeyError(f"Kolom target '{TARGET_COL}' tidak ditemukan. Kolom tersedia: {list(df_raw.columns)}")

df_nodup = df_raw.drop_duplicates().copy()
df_nodup[TARGET_COL] = pd.to_numeric(df_nodup[TARGET_COL], errors="coerce")
df_nodup = df_nodup.dropna(subset=[TARGET_COL]).copy()

print("\n=== CEK SYARAT MODUL (SEBELUM DROP KOLOM LEAKAGE) ===")
print("Ukuran bersih:", df_nodup.shape)
print("Lolos >= 20.000 baris?", df_nodup.shape[0] >= 20000)
print("Lolos >= 12 kolom?    ", df_nodup.shape[1] >= 12)

existing_drops = [c for c in DROP_COLS if c in df_nodup.columns]
print("\nMembuang kolom non-fitur / rawan leakage:", existing_drops)
df = df_nodup.drop(columns=existing_drops).copy()

feature_cols = [c for c in df.columns if c != TARGET_COL]
const_cols = [c for c in feature_cols if df[c].nunique(dropna=True) <= 1]
if const_cols:
    print("Membuang kolom konstan:", const_cols)
    df = df.drop(columns=const_cols)
    feature_cols = [c for c in feature_cols if c not in const_cols]

print("Ukuran akhir dipakai modeling (fitur + target):", df.shape)
print("Lolos >= 12 kolom setelah drop leakage?       ", df.shape[1] >= 12)
print("Fitur yang dipakai:", feature_cols)

# %% [4] Split Data Lebih Awal (80:20) & Bagi Kelas via Median Data Train (Anti-Leakage)
train_df, test_df = train_test_split(df, test_size=0.2, random_state=RANDOM_STATE)
median_threshold = float(train_df[TARGET_COL].median())
y_train = (train_df[TARGET_COL] >= median_threshold).astype(int).to_numpy()
y_test = (test_df[TARGET_COL] >= median_threshold).astype(int).to_numpy()
target_note = (
    f"Dibagi 2 kelas menggunakan median data latih: {median_threshold:.2f} "
    "(< median = Rendah, >= median = Tinggi)"
)

X_train = train_df[feature_cols].copy()
X_test = test_df[feature_cols].copy()

num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = [c for c in feature_cols if c not in num_cols]

# Normalisasi tipe kategorikal ke object + np.nan agar aman di pandas 3.x & scikit-learn
for c in cat_cols:
    X_train[c] = pd.Series(
        [np.nan if pd.isna(v) else str(v) for v in X_train[c]],
        index=X_train.index,
        dtype=object,
    )
    X_test[c] = pd.Series(
        [np.nan if pd.isna(v) else str(v) for v in X_test[c]],
        index=X_test.index,
        dtype=object,
    )

print(f"\nFitur numerik ({len(num_cols)}):", num_cols)
print(f"Fitur kategorikal ({len(cat_cols)}):", cat_cols)
for c in cat_cols:
    print(f"  - {c}: {X_train[c].nunique(dropna=True)} nilai unik")
print("Distribusi train [Rendah, Tinggi]:", np.bincount(y_train).tolist())
print("Distribusi test  [Rendah, Tinggi]:", np.bincount(y_test).tolist())

# %% [5] Preprocessor (RF tanpa scaling, FNN wajib StandardScaler)
def make_rf_preprocessor(numeric_features, categorical_features):
    transformers = []
    if numeric_features:
        transformers.append(("num", SimpleImputer(strategy="median"), numeric_features))
    if categorical_features:
        transformers.append(
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]),
                categorical_features,
            )
        )
    return ColumnTransformer(transformers=transformers)


def make_fnn_preprocessor(numeric_features, categorical_features):
    transformers = []
    if numeric_features:
        transformers.append(
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                numeric_features,
            )
        )
    if categorical_features:
        transformers.append(
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]),
                categorical_features,
            )
        )
    return ColumnTransformer(transformers=transformers)


def eval_binary(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


# %% [6] Model 1: Random Forest (Baseline & Hyperparameter Tuning)
# max_depth & min_samples_leaf dibatasi agar ukuran file aman untuk GitHub (<100 MB) dan kurangi overfitting
print("\n--- [1/3] Melatih Random Forest Baseline ---")
rf_base = Pipeline([
    ("preprocessor", make_rf_preprocessor(num_cols, cat_cols)),
    (
        "model",
        RandomForestClassifier(
            n_estimators=60,
            max_depth=12,
            min_samples_leaf=10,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    ),
])
t0 = time.time()
rf_base.fit(X_train, y_train)
rf_base_time = time.time() - t0
rf_base_metrics = eval_binary(y_test, rf_base.predict(X_test))
rf_base_metrics["train_time_sec"] = round(rf_base_time, 2)
print("RF Baseline:", rf_base_metrics)

print("\n--- [2/3] Tuning Random Forest (RandomizedSearchCV) ---")
rf_template = Pipeline([
    ("preprocessor", make_rf_preprocessor(num_cols, cat_cols)),
    ("model", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)),
])
param_dist = {
    "model__n_estimators": [80, 100, 120],
    "model__max_depth": [10, 14, 18],
    "model__min_samples_split": [10, 20],
    "model__min_samples_leaf": [5, 10, 20],
}
search = RandomizedSearchCV(
    rf_template,
    param_distributions=param_dist,
    n_iter=6,
    cv=3,
    scoring="f1",
    random_state=RANDOM_STATE,
    n_jobs=-1,
)
t0 = time.time()
search.fit(X_train, y_train)
rf_tuned_time = time.time() - t0
rf_tuned = search.best_estimator_
rf_tuned_metrics = eval_binary(y_test, rf_tuned.predict(X_test))
rf_tuned_metrics["train_time_sec"] = round(rf_tuned_time, 2)
rf_tuned_metrics["best_params"] = {k: str(v) for k, v in search.best_params_.items()}
print("RF Tuned:", rf_tuned_metrics)

# %% [7] Model 2: Feedforward Neural Network (FNN / Keras)
print("\n--- [3/3] Melatih Feedforward Neural Network (FNN) ---")
fnn_preprocessor = make_fnn_preprocessor(num_cols, cat_cols)
X_train_fnn = fnn_preprocessor.fit_transform(X_train).astype(np.float32)
X_test_fnn = fnn_preprocessor.transform(X_test).astype(np.float32)

fnn_model = keras.Sequential([
    layers.Input(shape=(X_train_fnn.shape[1],)),
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(32, activation="relu"),
    layers.Dropout(0.2),
    layers.Dense(1, activation="sigmoid"),
])
fnn_model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss="binary_crossentropy",
    metrics=["accuracy"],
)
early_stop = keras.callbacks.EarlyStopping(
    monitor="val_loss", patience=5, restore_best_weights=True
)

t0 = time.time()
history = fnn_model.fit(
    X_train_fnn,
    y_train.astype(np.float32),
    validation_split=0.2,
    epochs=35,
    batch_size=256,
    callbacks=[early_stop],
    verbose=1,
)
fnn_time = time.time() - t0
fnn_probs = fnn_model.predict(X_test_fnn, verbose=0).ravel()
fnn_preds = (fnn_probs >= 0.5).astype(int)
fnn_metrics = eval_binary(y_test, fnn_preds)
fnn_metrics["train_time_sec"] = round(fnn_time, 2)
fnn_metrics["epochs_trained"] = len(history.history["loss"])
print("FNN:", fnn_metrics)

# %% [8] Ekstrak Feature Importance dari Random Forest Tuned
raw_names = rf_tuned.named_steps["preprocessor"].get_feature_names_out()
clean_names = [n.replace("num__", "").replace("cat__", "") for n in raw_names]
importances = rf_tuned.named_steps["model"].feature_importances_
feat_imp_df = (
    pd.DataFrame({"feature": clean_names, "importance": importances})
    .sort_values("importance", ascending=False)
    .reset_index(drop=True)
)

# %% [9] Simpan Grafik Evaluasi ke Folder assets/
sns.set_theme(style="whitegrid")

# 9a. Confusion Matrix 2x2 berdampingan
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, title, cm in zip(
    axes,
    ["Random Forest (Tuned)", "Feedforward Neural Network (FNN)"],
    [rf_tuned_metrics["confusion_matrix"], fnn_metrics["confusion_matrix"]],
):
    sns.heatmap(
        np.array(cm),
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Rendah", "Tinggi"],
        yticklabels=["Rendah", "Tinggi"],
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
plt.tight_layout()
plt.savefig(ASSETS_DIR / "cm_comparison.png", dpi=150)
plt.close()

# 9b. Kurva Training vs Validation Loss & Accuracy FNN
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(history.history["loss"], label="Train Loss")
axes[0].plot(history.history["val_loss"], label="Val Loss")
axes[0].set_title("Kurva Loss FNN")
axes[0].set_xlabel("Epoch")
axes[0].legend()
axes[1].plot(history.history["accuracy"], label="Train Accuracy")
axes[1].plot(history.history["val_accuracy"], label="Val Accuracy")
axes[1].set_title("Kurva Accuracy FNN")
axes[1].set_xlabel("Epoch")
axes[1].legend()
plt.tight_layout()
plt.savefig(ASSETS_DIR / "fnn_history.png", dpi=150)
plt.close()

# 9c. Perbandingan Metrik
comp_df = pd.DataFrame([
    {
        "Model": "RF Baseline",
        "Accuracy": rf_base_metrics["accuracy"],
        "Precision": rf_base_metrics["precision"],
        "Recall": rf_base_metrics["recall"],
        "F1-Score": rf_base_metrics["f1"],
    },
    {
        "Model": "RF Tuned",
        "Accuracy": rf_tuned_metrics["accuracy"],
        "Precision": rf_tuned_metrics["precision"],
        "Recall": rf_tuned_metrics["recall"],
        "F1-Score": rf_tuned_metrics["f1"],
    },
    {
        "Model": "FNN (Keras)",
        "Accuracy": fnn_metrics["accuracy"],
        "Precision": fnn_metrics["precision"],
        "Recall": fnn_metrics["recall"],
        "F1-Score": fnn_metrics["f1"],
    },
]).melt(id_vars="Model", var_name="Metrik", value_name="Skor")
plt.figure(figsize=(8, 4.5))
sns.barplot(data=comp_df, x="Metrik", y="Skor", hue="Model")
plt.ylim(0, 1.05)
plt.title("Perbandingan Performa Model")
plt.tight_layout()
plt.savefig(ASSETS_DIR / "model_comparison.png", dpi=150)
plt.close()

# 9d. Top 10 Feature Importance (Random Forest)
top_k = feat_imp_df.head(10).iloc[::-1]
plt.figure(figsize=(8, 5))
plt.barh(top_k["feature"], top_k["importance"], color="#2b6cb0")
plt.title("10 Faktor Paling Berpengaruh (Random Forest)")
plt.xlabel("Feature Importance")
plt.tight_layout()
plt.savefig(ASSETS_DIR / "feature_importance.png", dpi=150)
plt.close()

# %% [10] Simpan Model (Terkompresi), Metrik JSON & Skema Input Streamlit
rf_path = MODELS_DIR / "rf_model.joblib"
prep_path = MODELS_DIR / "fnn_preprocessor.joblib"
fnn_path = MODELS_DIR / "fnn_model.keras"

joblib.dump(rf_tuned, rf_path, compress=3)
joblib.dump(fnn_preprocessor, prep_path, compress=3)
fnn_model.save(fnn_path)

rf_mb = round(rf_path.stat().st_size / (1024 * 1024), 2)
fnn_mb = round(fnn_path.stat().st_size / (1024 * 1024), 2)

metrics_payload = {
    "dataset_source": DATASET_SOURCE,
    "dataset_file": DATA_PATH.name,
    "raw_shape": [int(df_raw.shape[0]), int(df_raw.shape[1])],
    "nodup_shape": [int(df_nodup.shape[0]), int(df_nodup.shape[1])],
    "clean_shape": [int(df.shape[0]), int(df.shape[1])],
    "num_features": len(feature_cols),
    "train_size": int(len(X_train)),
    "test_size": int(len(X_test)),
    "target_col": TARGET_COL,
    "target_note": target_note,
    "median_threshold": median_threshold,
    "dropped_cols": existing_drops + const_cols,
    "class_dist_train": {"Rendah": int((y_train == 0).sum()), "Tinggi": int((y_train == 1).sum())},
    "model_sizes_mb": {"rf_tuned_mb": rf_mb, "fnn_mb": fnn_mb},
    "models": {
        "rf_baseline": rf_base_metrics,
        "rf_tuned": rf_tuned_metrics,
        "fnn": fnn_metrics,
    },
    "top_features": feat_imp_df.head(10).to_dict(orient="records"),
}
with open(MODELS_DIR / "metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics_payload, f, indent=2)

# Skema form input + 2 profil preset otomatis dari median/modus tiap kelas di data train
feature_schema = {
    "numeric_cols": num_cols,
    "categorical_cols": cat_cols,
    "all_cols": feature_cols,
    "fields": {},
    "presets": {"Rendah": {}, "Tinggi": {}},
}
for col in num_cols:
    s = train_df[col].dropna().astype(float)
    is_int = bool(pd.api.types.is_integer_dtype(train_df[col]))
    low_val = float(train_df.loc[y_train == 0, col].dropna().median())
    high_val = float(train_df.loc[y_train == 1, col].dropna().median())
    feature_schema["fields"][col] = {
        "type": "numeric",
        "min": float(s.min()),
        "max": float(s.max()),
        "median": float(s.median()),
        "is_int": is_int,
    }
    feature_schema["presets"]["Rendah"][col] = int(round(low_val)) if is_int else round(low_val, 2)
    feature_schema["presets"]["Tinggi"][col] = int(round(high_val)) if is_int else round(high_val, 2)

for col in cat_cols:
    s = X_train[col].dropna().astype(str)
    options = sorted(s.unique().tolist())
    default_opt = str(s.mode().iloc[0]) if not s.mode().empty else options[0]
    mode_low = X_train.loc[y_train == 0, col].dropna().astype(str).mode()
    mode_high = X_train.loc[y_train == 1, col].dropna().astype(str).mode()
    feature_schema["fields"][col] = {
        "type": "categorical",
        "options": options,
        "default": default_opt,
    }
    feature_schema["presets"]["Rendah"][col] = str(mode_low.iloc[0]) if not mode_low.empty else default_opt
    feature_schema["presets"]["Tinggi"][col] = str(mode_high.iloc[0]) if not mode_high.empty else default_opt

with open(MODELS_DIR / "feature_schema.json", "w", encoding="utf-8") as f:
    json.dump(feature_schema, f, indent=2)

print("\n=== SELESAI ===")
print(f"Ukuran file rf_model.joblib : {rf_mb} MB")
print(f"Ukuran file fnn_model.keras : {fnn_mb} MB")
print("Top 5 fitur paling berpengaruh:")
print(feat_imp_df.head(5).to_string(index=False))