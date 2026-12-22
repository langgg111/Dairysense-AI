from pathlib import Path
import pandas as pd

data_dir = Path("data")
csv_files = sorted(data_dir.rglob("*.csv"))

if not csv_files:
    isi_folder = [p.name for p in data_dir.iterdir()] if data_dir.exists() else []
    print("Belum ada file .csv di dalam folder data/.")
    print("Isi folder data/ saat ini:", isi_folder)
    print("Jika masih berupa .zip, ekstrak dulu lalu simpan file .csv ke folder data/.")
    raise SystemExit(1)

target_csv = data_dir / "dataset.csv" if (data_dir / "dataset.csv").exists() else csv_files[0]
print(f"Membaca file: {target_csv}")

df = pd.read_csv(target_csv)
df_nodup = df.drop_duplicates()

print("\n=== UKURAN DATA ===")
print("Mentah (baris, kolom)       :", df.shape)
print("Duplikat                    :", int(df.duplicated().sum()))
print("Tanpa duplikat              :", df_nodup.shape)
print("Lolos >= 20.000 baris?      :", df_nodup.shape[0] >= 20000)
print("Lolos >= 12 kolom?          :", df_nodup.shape[1] >= 12)

print("\n=== NAMA KOLOM (PERSIS) ===")
for i, col in enumerate(df.columns, start=1):
    print(f"{i:2d}. {repr(col)}")

print("\n=== RINGKASAN TIPE, MISSING & NILAI UNIK ===")
ringkasan = pd.DataFrame({
    "dtype": df.dtypes,
    "missing": df.isna().sum(),
    "nunique": df.nunique(),
})
print(ringkasan.to_string())

print("\n=== CONTOH 3 BARIS PERTAMA ===")
print(df.head(3).T.to_string())