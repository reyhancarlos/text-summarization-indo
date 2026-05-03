This project compares extractive (TextRank) and abstractive (Transformer mT5) approaches for Indonesian news text summarization using the Liputan6 dataset, evaluated with ROUGE metrics.

# Analisis Performa Model Text Summarization pada Artikel Berita Online Berbahasa Indonesia
Dataset Liputan6 merupakan dataset publik sehingga tidak disertakan secara langsung dalam folder pengumpulan. Dataset digunakan sebagai sumber data eksperimen dengan mengambil subset yang representatif. Dataset dapat diakses melalui: https://github.com/fajri91/sum_liputan6

## Deskripsi Proyek
Proyek ini bertujuan untuk menganalisis dan membandingkan performa dua pendekatan text summarization pada artikel berita online berbahasa Indonesia, yaitu:
1. Extractive Summarization menggunakan algoritma TextRank
2. Abstractive Summarization menggunakan model Transformer (mT5)

Dataset yang digunakan berasal dari artikel berita Liputan6 yang telah memiliki ringkasan referensi (ground truth). Evaluasi performa dilakukan menggunakan metrik ROUGE.

## Struktur Direktori
text-summarization-indo/
│
├── data/
│ └── liputan6/train/ # Dataset artikel dan ringkasan
│
├── eda/
│ └── eda_analysis.py # Exploratory Data Analysis
│
├── models/
│ ├── textrank_summarizer.py # Model extractive (TextRank)
│ └── abstractive_summarizer.py# Model abstractive (Transformer)
│
├── evaluation/
│ └── rouge_evaluation.py # Evaluasi ROUGE
│
├── demo/
│ ├── input_article.txt # Contoh input demo
│ ├── demo_extractive.py # Demo extractive summarization
│ └── demo_abstractive.py # Demo abstractive summarization
│
├── results/
│ ├── eda_statistics.csv
│ ├── histogram_article_length.png
│ ├── histogram_summary_length.png
│ └── rouge_comparison.csv
│
└── README.md


---

## Dataset
- Sumber: Dataset Liputan6 (artikel berita berbahasa Indonesia)
- Isi Data:
  - `clean_article` : Teks artikel berita
  - `clean_summary` : Ringkasan manual (ground truth)
- Dataset digunakan khusus untuk keperluan akademik dan riset.

---

## Exploratory Data Analysis (EDA)
EDA dilakukan untuk memahami karakteristik dataset, meliputi:
- Distribusi panjang artikel
- Distribusi panjang ringkasan
- Statistik deskriptif (mean, median, min, max)

### Menjalankan EDA
```bash
python eda/eda_analysis.py

Output:
Grafik histogram panjang artikel dan ringkasan
File statistik: results/eda_statistics.csv

Model yang Digunakan
1. Extractive Summarization (TextRank)
Menggunakan TF-IDF dan PageRank
Memilih kalimat paling penting dari artikel asli
Implementasi terdapat pada:
models/textrank_summarizer.py

2. Abstractive Summarization (Transformer)
Menggunakan model pretrained mT5_multilingual_XLSum
Menghasilkan ringkasan dalam bentuk kalimat baru
Implementasi terdapat pada:
models/abstractive_summarizer.py

Evaluasi Model
Evaluasi dilakukan menggunakan metrik ROUGE:
ROUGE-1
ROUGE-2
ROUGE-L

Menjalankan Evaluasi
python evaluation/rouge_evaluation.py

Output:
Tabel perbandingan skor ROUGE
File hasil evaluasi: results/rouge_comparison.csv

Demo Program
Folder demo/ digunakan untuk mendemokan cara kerja sistem secara sederhana.
Demo Extractive
python demo/demo_extractive.py
Demo Abstractive
python demo/demo_abstractive.py

Program akan menampilkan ringkasan langsung di terminal berdasarkan artikel contoh.

Kesimpulan
Berdasarkan hasil evaluasi ROUGE, model abstractive berbasis Transformer menunjukkan performa yang sedikit lebih baik dibandingkan model extractive TextRank, terutama dalam menangkap konteks dan struktur kalimat. Namun, TextRank tetap memberikan hasil yang kompetitif dengan kompleksitas yang lebih rendah.

Referensi
Mihalcea, R., & Tarau, P. (2004). TextRank: Bringing Order into Texts.
HuggingFace Transformers: https://huggingface.co/docs/transformers
Dataset Liputan6: https://github.com/fajri91/sum_liputan6
