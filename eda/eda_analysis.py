import os
import json
import pandas as pd
import matplotlib.pyplot as plt

DATA_DIR = "data/liputan6/train"

articles = []
summaries = []

files = os.listdir(DATA_DIR)

# Ambil 1000 data saja biar cepat
for filename in files[:1000]:
    with open(os.path.join(DATA_DIR, filename), "r", encoding="utf-8") as f:
        data = json.load(f)

    articles.append(data["clean_article"])
    summaries.append(data["clean_summary"])

# Buat DataFrame
df = pd.DataFrame({
    "article": articles,
    "summary": summaries
})

# =========================
# HITUNG PANJANG TEKS
# =========================
def flatten_and_count(text):
    # text = list of list of string
    flat_text = []
    for part in text:
        if isinstance(part, list):
            flat_text.extend(part)
        else:
            flat_text.append(part)
    return len(" ".join(flat_text).split())

df["article_length"] = df["article"].apply(flatten_and_count)
df["summary_length"] = df["summary"].apply(flatten_and_count)

# =========================
# TABEL STATISTIK (UNTUK PPT)
# =========================
stats = df[["article_length", "summary_length"]].describe()
print("\nStatistik Panjang Teks:")
print(stats)

# Simpan ke CSV (opsional, tapi bagus buat laporan)
stats.to_csv("results/eda_statistics.csv")

# =========================
# HISTOGRAM PANJANG ARTIKEL
# =========================
plt.figure()
plt.hist(df["article_length"], bins=30)
plt.title("Distribusi Panjang Artikel Berita")
plt.xlabel("Jumlah Kata")
plt.ylabel("Frekuensi")
plt.tight_layout()
plt.savefig("results/histogram_article_length.png")
plt.show()

# =========================
# HISTOGRAM PANJANG RINGKASAN
# =========================
plt.figure()
plt.hist(df["summary_length"], bins=30)
plt.title("Distribusi Panjang Ringkasan Berita")
plt.xlabel("Jumlah Kata")
plt.ylabel("Frekuensi")
plt.tight_layout()
plt.savefig("results/histogram_summary_length.png")
plt.show()
