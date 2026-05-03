import os
import json
import pandas as pd
from rouge_score import rouge_scorer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import networkx as nx
import numpy as np

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# =========================
# KONFIGURASI
# =========================
DATA_DIR = "data/liputan6/train"
N_SAMPLES = 5
TOP_N = 5

MODEL_NAME = "csebuetnlp/mT5_multilingual_XLSum"

# =========================
# LOAD MODEL ABSTRAKTIVE
# =========================
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

# =========================
# INIT ROUGE
# =========================
scorer = rouge_scorer.RougeScorer(
    ["rouge1", "rouge2", "rougeL"],
    use_stemmer=True
)

results = []

files = os.listdir(DATA_DIR)[:N_SAMPLES]

for filename in files:
    with open(os.path.join(DATA_DIR, filename), "r", encoding="utf-8") as f:
        data = json.load(f)

    # ===== ARTICLE =====
    sentences = []
    for paragraph in data["clean_article"]:
        sentence = " ".join(paragraph)
        sentence = sentence.replace(" ,", ",").replace(" .", ".")
        sentence = sentence.replace(" :", ":").replace(" (", "(").replace(" )", ")")
        sentences.append(sentence)

    article_text = " ".join(sentences)

    # ===== GOLD SUMMARY =====
    gold = []
    for paragraph in data["clean_summary"]:
        gold.append(" ".join(paragraph))
    gold_summary = " ".join(gold)

    # =========================
    # TEXT RANK (EXTRACTIVE)
    # =========================
    vectorizer = TfidfVectorizer()
    tfidf = vectorizer.fit_transform(sentences)
    sim_matrix = cosine_similarity(tfidf, tfidf)

    graph = nx.from_numpy_array(sim_matrix)
    scores = nx.pagerank(graph)

    ranked = sorted(
        ((scores[i], s) for i, s in enumerate(sentences)),
        reverse=True
    )

    extractive_summary = " ".join([s for _, s in ranked[:TOP_N]])

    # =========================
    # ABSTRAKTIVE (TRANSFORMER)
    # =========================
    inputs = tokenizer(
        article_text,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    summary_ids = model.generate(
        inputs["input_ids"],
        max_length=80,
        min_length=30,
        num_beams=4,
        length_penalty=1.5,
        early_stopping=True
    )

    abstractive_summary = tokenizer.decode(
        summary_ids[0],
        skip_special_tokens=True
    )

    # =========================
    # ROUGE SCORE
    # =========================
    rouge_ext = scorer.score(gold_summary, extractive_summary)
    rouge_abs = scorer.score(gold_summary, abstractive_summary)

    results.append({
        "file": filename,
        "model": "TextRank",
        "ROUGE-1": rouge_ext["rouge1"].fmeasure,
        "ROUGE-2": rouge_ext["rouge2"].fmeasure,
        "ROUGE-L": rouge_ext["rougeL"].fmeasure
    })

    results.append({
        "file": filename,
        "model": "Transformer",
        "ROUGE-1": rouge_abs["rouge1"].fmeasure,
        "ROUGE-2": rouge_abs["rouge2"].fmeasure,
        "ROUGE-L": rouge_abs["rougeL"].fmeasure
    })

# =========================
# TABEL HASIL
# =========================
df = pd.DataFrame(results)
print("\nHasil Evaluasi ROUGE:")
print(df)

# Rata-rata per model
avg = df.groupby("model")[["ROUGE-1", "ROUGE-2", "ROUGE-L"]].mean()
print("\nRata-rata ROUGE:")
print(avg)

avg.to_csv("results/rouge_comparison.csv")
