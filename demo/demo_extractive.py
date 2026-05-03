from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import networkx as nx

# Baca artikel
with open("demo/input_article.txt", "r", encoding="utf-8") as f:
    text = f.read()

sentences = text.split(".")

# TF-IDF
vectorizer = TfidfVectorizer()
tfidf = vectorizer.fit_transform(sentences)
sim_matrix = cosine_similarity(tfidf, tfidf)

# PageRank
graph = nx.from_numpy_array(sim_matrix)
scores = nx.pagerank(graph)

ranked = sorted(
    ((scores[i], s) for i, s in enumerate(sentences)),
    reverse=True
)

summary = " ".join([s for _, s in ranked[:3]])

print("=== DEMO EXTRACTIVE (TextRank) ===")
print(summary)
