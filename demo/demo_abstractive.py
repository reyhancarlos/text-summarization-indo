from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_NAME = "csebuetnlp/mT5_multilingual_XLSum"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

# Baca artikel
with open("demo/input_article.txt", "r", encoding="utf-8") as f:
    article = f.read()

inputs = tokenizer(
    article,
    return_tensors="pt",
    truncation=True,
    max_length=512
)

summary_ids = model.generate(
    inputs["input_ids"],
    max_length=60,
    min_length=30,
    num_beams=4,
    length_penalty=1.5,
    early_stopping=True
)

summary = tokenizer.decode(
    summary_ids[0],
    skip_special_tokens=True
)

print("=== DEMO ABSTRAKTIVE (Transformer) ===")
print(summary)
