from fastapi import FastAPI, Body, HTTPException
from fastapi.responses import FileResponse
from transformers import pipeline, GPT2LMHeadModel, GPT2Tokenizer
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import torch
import numpy as np
import re
import unicodedata
import os

app = FastAPI(
    title="AI + Copy Detection API",
    description="Detects AI-generated content and copy/plagiarism using multiple models.",
    version="1.0.0"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------------- LOAD MODELS ONCE ----------------

print("Loading RoBERTa Base...")
roberta_base = pipeline(
    "text-classification",
    model="openai-community/roberta-base-openai-detector"
)

print("Loading GPT-2...")
gpt2_model = GPT2LMHeadModel.from_pretrained("gpt2")
gpt2_tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

print("Loading Sentence Transformer...")
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

print("All models loaded successfully.")

# In-memory store for copy detection
stored_texts: list[str] = []
stored_embeddings: list = []

# ---------------- UTILITIES ----------------

def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    return text.strip()


def split_into_token_chunks(text: str, tokenizer, max_tokens: int):
    tokens = tokenizer.encode(text)
    for i in range(0, len(tokens), max_tokens):
        chunk_tokens = tokens[i:i + max_tokens]
        yield tokenizer.decode(chunk_tokens, skip_special_tokens=True)


def get_ai_score(result) -> float:
    try:
        label = result[0]["label"].lower()
        confidence = result[0]["score"] * 100
        return confidence if "fake" in label else 100 - confidence
    except Exception:
        return 0.0


def perplexity_score(text: str) -> float:
    try:
        encodings = gpt2_tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=1024
        )
        input_ids = encodings.input_ids

        with torch.no_grad():
            outputs = gpt2_model(input_ids, labels=input_ids)
            loss = outputs.loss
            perplexity = torch.exp(loss).item()

        score = 100 / (1 + perplexity)
        return float(min(max(score, 0), 100))
    except Exception:
        return 0.0


def stylometric_score(text: str) -> float:
    sentences = re.split(r'[.!?]', text)
    sentences = [s for s in sentences if s.strip()]

    if not sentences:
        return 0.0

    words = text.split()
    avg_sentence_length = np.mean([len(s.split()) for s in sentences])
    lexical_diversity = len(set(words)) / max(len(words), 1)

    score = (avg_sentence_length + lexical_diversity * 100) / 2
    return float(min(score, 100))


def classify_risk(score: float) -> str:
    if score < 40:
        return "Low"
    elif score < 70:
        return "Medium"
    return "High"


# ---------------- COPY DETECTION ----------------

def tfidf_similarity(text: str) -> float:
    if not stored_texts:
        return 0.0
    vectorizer = TfidfVectorizer()
    all_texts = stored_texts + [text]
    tfidf_matrix = vectorizer.fit_transform(all_texts)
    similarity = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1])
    return float(np.max(similarity) * 100)


def embedding_similarity(text: str) -> float:
    if not stored_embeddings:
        return 0.0
    new_embedding = embedding_model.encode([text])
    similarities = cosine_similarity(new_embedding, stored_embeddings)
    return float(np.max(similarities) * 100)


def ngram_overlap(text: str, n: int = 3) -> float:
    if not stored_texts:
        return 0.0

    words = text.split()
    if len(words) < n:
        return 0.0

    ngrams = set(zip(*[words[i:] for i in range(n)]))
    max_overlap = 0.0

    for old_text in stored_texts:
        old_words = old_text.split()
        if len(old_words) < n:
            continue
        old_ngrams = set(zip(*[old_words[i:] for i in range(n)]))
        overlap = len(ngrams & old_ngrams) / max(len(ngrams), 1)
        max_overlap = max(max_overlap, overlap)

    return max_overlap * 100


# ---------------- ROUTES ----------------

@app.get("/")
def serve_frontend():
    html_path = os.path.join(BASE_DIR, "index.html")
    if os.path.exists(html_path):
        return FileResponse(html_path, media_type="text/html")
    return {"status": "ok", "message": "index.html not found. Place it in the same folder as main.py."}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/analyze")
async def analyze_text(
    text: str = Body(..., media_type="text/plain")
):
    text = clean_text(text)

    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    if len(text.split()) < 5:
        raise HTTPException(status_code=400, detail="Text is too short. Please provide at least 5 words.")

    chunks = list(split_into_token_chunks(text, gpt2_tokenizer, max_tokens=900))

    scores_base = []
    scores_perplexity = []
    scores_stylometry = []

    for chunk in chunks:
        if not chunk.strip():
            continue

        scores_base.append(get_ai_score(
            roberta_base(chunk, truncation=True, max_length=512)
        ))
        scores_perplexity.append(perplexity_score(chunk))
        scores_stylometry.append(stylometric_score(chunk))

    if not scores_base:
        raise HTTPException(status_code=422, detail="Could not process text into valid chunks.")

    score_base = float(np.mean(scores_base))
    score_perplexity = float(np.mean(scores_perplexity))
    score_stylometry = float(np.mean(scores_stylometry))

    final_ai_score = float(np.mean([
        score_base,
        score_perplexity,
        score_stylometry
    ]))

    risk_level = classify_risk(final_ai_score)

    tfidf_score = tfidf_similarity(text)
    embedding_score = embedding_similarity(text)
    ngram_score = ngram_overlap(text)

    final_copy_score = float(np.mean([tfidf_score, embedding_score, ngram_score]))

    stored_texts.append(text)
    stored_embeddings.append(embedding_model.encode([text])[0])

    return {
        "ai_detection": {
            "roberta_base_percent": round(score_base, 2),
            "perplexity_percent": round(score_perplexity, 2),
            "stylometry_percent": round(score_stylometry, 2),
            "final_ai_probability_percent": round(final_ai_score, 2),
            "risk_level": risk_level
        },
        "copy_detection": {
            "tfidf_percent": round(tfidf_score, 2),
            "embedding_percent": round(embedding_score, 2),
            "ngram_overlap_percent": round(ngram_score, 2),
            "final_copy_percent": round(final_copy_score, 2),
            "copy_flag": final_copy_score > 80
        },
        "meta": {
            "processed_chunks": len(chunks),
            "word_count": len(text.split()),
            "char_count": len(text)
        }
    }