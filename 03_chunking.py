"""
Step 3: Chunking
------------------
Splits each cleaned chapter into overlapping word chunks so retrieval can
work at paragraph-ish granularity instead of whole-chapter granularity.
"""

import json
from importlib import import_module
from pathlib import Path

preprocessing = import_module("02_preprocessing")

DATA_DIR = Path(__file__).parent / "data"
CHUNKS_PATH = DATA_DIR / "chunks.json"

CHUNK_SIZE = 120
CHUNK_OVERLAP = 30


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    words = text.split()
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0:
        raise ValueError("overlap cannot be negative")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start += chunk_size - overlap
    return chunks


def build_chunks(documents=None, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    documents = documents if documents is not None else preprocessing.documents
    rows = []
    for doc in documents:
        pieces = chunk_text(doc["text"], chunk_size, overlap)
        for chunk_index, chunk_value in enumerate(pieces):
            rows.append(
                {
                    "chunk_id": f"doc{doc['document_id']}_chunk_{chunk_index}",
                    "document_id": doc["document_id"],
                    "title": doc["title"],
                    "part": doc["part"],
                    "part_name": doc["part_name"],
                    "chunk_text": chunk_value,
                    "word_count": len(chunk_value.split()),
                    "search_text": f"{doc['title']} {doc['part_name']} {chunk_value}",
                }
            )
    return rows


def load_chunks():
    if CHUNKS_PATH.exists():
        with open(CHUNKS_PATH, encoding="utf-8") as f:
            return json.load(f)
    return build_chunks()


chunks = load_chunks()


if __name__ == "__main__":
    DATA_DIR.mkdir(exist_ok=True)
    rows = build_chunks()
    with open(CHUNKS_PATH, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    print(f"Built {len(rows)} chunks -> {CHUNKS_PATH}")
