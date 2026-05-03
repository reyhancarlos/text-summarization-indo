import os
import json
import numpy as np
import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_DIR = "data/liputan6/train"
TOP_N = 5  # jumlah kalimat ringkasan

# =========================
# LOAD 1 ARTIKEL CONTOH
# =========================
files = os.listdir(DATA_DIR)
sample_file = files[0]

with open(os.path.join(DATA_DIR, sample_file), "r", encoding="utf-8") as f:
    data = json.load(f)

# clean_article: list of list kalimat → flatten
sentences = []

for paragraph in data["clean_article"]:
    # paragraph = list token → gabungkan jadi 1 kalimat
    sentence = " ".join(paragraph)
    sentence = sentence.replace(" ,", ",").replace(" .", ".")
    sentence = sentence.replace(" :", ":").replace(" (", "(").replace(" )", ")")

    if len(sentence.split()) >= 5:
        sentences.append(sentence)
        
print("Jumlah kalimat:", len(sentences))

# =========================
# TEXT RANK IMPLEMENTATION
# =========================
vectorizer = TfidfVectorizer()
tfidf = vectorizer.fit_transform(sentences)

similarity_matrix = cosine_similarity(tfidf, tfidf)

graph = nx.from_numpy_array(similarity_matrix)
scores = nx.pagerank(graph)

# ambil TOP_N kalimat terbaik
ranked_sentences = sorted(
    ((scores[i], s) for i, s in enumerate(sentences)),
    reverse=True
)

summary_sentences = []
seen = set()

for _, sent in ranked_sentences:
    # filter kalimat terlalu pendek
    if len(sent.split()) < 5:
        continue

    # hilangkan duplikasi
    if sent.lower() in seen:
        continue

    summary_sentences.append(sent)
    seen.add(sent.lower())

    if len(summary_sentences) == TOP_N:
        break

# =========================
# OUTPUT
# =========================
print("\n=== POTONGAN ARTIKEL ASLI ===")
print(" ".join(sentences[:5]), "...\n")

print("=== RINGKASAN TEXT RANK ===")
for i, sent in enumerate(summary_sentences, 1):
    print(f"{i}. {sent}")
