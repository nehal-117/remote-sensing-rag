"""
Step 4: Vector Representation
-------------------------------
Builds two representations for every chunk:
  1. Lexical (TF-IDF over 1-2 grams)
  2. Semantic (sentence-transformers embeddings, all-MiniLM-L6-v2)

And combines them into a hybrid retriever, matching the approach that was
validated (alpha sweep + MRR) in the research notebook.
"""

from importlib import import_module

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

chunking = import_module("03_chunking")
preprocessing = import_module("02_preprocessing")

normalize_lexical_text = preprocessing.normalize_lexical_text
chunks = chunking.chunks

MODEL_NAME = "all-MiniLM-L6-v2"
HYBRID_ALPHA = 0.45  # weight given to the semantic score (chosen via MRR sweep)

# --- Lexical representation (TF-IDF) ---
tfidf_vectorizer = TfidfVectorizer(ngram_range=(1, 2))
tfidf_matrix = tfidf_vectorizer.fit_transform(
    [normalize_lexical_text(chunk["search_text"]) for chunk in chunks]
)

# --- Semantic representation (embeddings) ---
embedding_model = SentenceTransformer(MODEL_NAME)
chunk_embeddings = embedding_model.encode(
    [chunk["search_text"] for chunk in chunks],
    convert_to_numpy=True,
    normalize_embeddings=True,
)


def min_max_normalize(scores):
    scores = np.array(scores, dtype=float)
    lo, hi = scores.min(), scores.max()
    if hi == lo:
        return np.zeros_like(scores)
    return (scores - lo) / (hi - lo)


def retrieve_top_k_tfidf(query, k=5):
    q_vec = tfidf_vectorizer.transform([normalize_lexical_text(query)])
    scores = cosine_similarity(q_vec, tfidf_matrix).flatten()
    ranking = np.argsort(scores)[::-1][:k]
    return [{**chunks[i], "score": float(scores[i])} for i in ranking]


def retrieve_top_k_semantic(query, k=5):
    q_emb = embedding_model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
    scores = cosine_similarity(q_emb, chunk_embeddings).flatten()
    ranking = np.argsort(scores)[::-1][:k]
    return [{**chunks[i], "score": float(scores[i])} for i in ranking]


def retrieve_top_k_hybrid(query, alpha=HYBRID_ALPHA, k=5):
    q_lex = tfidf_vectorizer.transform([normalize_lexical_text(query)])
    lex_scores = cosine_similarity(q_lex, tfidf_matrix).flatten()

    q_sem = embedding_model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
    sem_scores = cosine_similarity(q_sem, chunk_embeddings).flatten()

    combined = alpha * min_max_normalize(sem_scores) + (1 - alpha) * min_max_normalize(lex_scores)
    ranking = np.argsort(combined)[::-1][:k]
    return [
        {
            **chunks[i],
            "tfidf_score": float(lex_scores[i]),
            "semantic_score": float(sem_scores[i]),
            "score": float(combined[i]),
        }
        for i in ranking
    ]
