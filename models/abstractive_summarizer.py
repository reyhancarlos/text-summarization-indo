import os
import json
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

DATA_DIR = "data/liputan6/train"
MAX_INPUT = 512   # batas input token
MAX_OUTPUT = 80   # panjang ringkasan

# =========================
# LOAD MODEL & TOKENIZER
# =========================
model_name = "csebuetnlp/mT5_multilingual_XLSum"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

# =========================
# LOAD 1 ARTIKEL CONTOH
# =========================
files = os.listdir(DATA_DIR)
sample_file = files[0]

with open(os.path.join(DATA_DIR, sample_file), "r", encoding="utf-8") as f:
    data = json.load(f)

# clean_article: token per paragraf → gabungkan
sentences = []
for paragraph in data["clean_article"]:
    sentence = " ".join(paragraph)
    sentence = sentence.replace(" ,", ",").replace(" .", ".")
    sentence = sentence.replace(" :", ":").replace(" (", "(").replace(" )", ")")
    sentences.append(sentence)

article_text = " ".join(sentences)

print("=== POTONGAN ARTIKEL ASLI ===")
print(article_text[:500], "...\n")

# =========================
# ABSTRAKTIVE SUMMARIZATION
# =========================
inputs = tokenizer(
    article_text,
    return_tensors="pt",
    truncation=True,
    max_length=MAX_INPUT
)

summary_ids = model.generate(
    inputs["input_ids"],
    max_length=MAX_OUTPUT,
    min_length=30,
    num_beams=4,
    length_penalty=1.5,
    early_stopping=True
)

summary_text = tokenizer.decode(
    summary_ids[0],
    skip_special_tokens=True
)

print("=== RINGKASAN ABSTRAKTIVE (TRANSFORMER) ===")
print(summary_text)
