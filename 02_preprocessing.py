"""
Step 2: Preprocessing
----------------------
Cleans the raw chapter text extracted from the PDF (fixes hyphenation breaks,
strips form-feed characters, normalizes whitespace) and provides a lexical
normalizer used later for TF-IDF search.
"""

import json
import re
from importlib import import_module
from pathlib import Path

documents_module = import_module("01_documents")

DATA_DIR = Path(__file__).parent / "data"
CLEAN_DOCUMENTS_PATH = DATA_DIR / "clean_documents.json"


def fix_hyphenation(text):
    """Rejoin words that were split across a line break by the PDF layout."""
    return re.sub(r"(\w)-\n(\w)", r"\1\2", text)


def clean_document_text(raw_text):
    text = raw_text.replace("\x0c", " ")
    text = fix_hyphenation(text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n\n", text)
    return text.strip()


def normalize_lexical_text(text):
    """Normalize text for TF-IDF matching (lowercase, strip punctuation/noise)."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s\-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_clean_documents(raw_documents=None):
    raw_documents = raw_documents if raw_documents is not None else documents_module.documents
    clean_docs = []
    for doc in raw_documents:
        clean_doc = dict(doc)
        clean_doc["text"] = clean_document_text(doc["text"])
        clean_docs.append(clean_doc)
    return clean_docs


def load_clean_documents():
    if CLEAN_DOCUMENTS_PATH.exists():
        with open(CLEAN_DOCUMENTS_PATH, encoding="utf-8") as f:
            return json.load(f)
    return build_clean_documents()


documents = load_clean_documents()


if __name__ == "__main__":
    DATA_DIR.mkdir(exist_ok=True)
    docs = build_clean_documents()
    with open(CLEAN_DOCUMENTS_PATH, "w", encoding="utf-8") as f:
        json.dump(docs, f, ensure_ascii=False, indent=2)
    print(f"Cleaned {len(docs)} chapters -> {CLEAN_DOCUMENTS_PATH}")
