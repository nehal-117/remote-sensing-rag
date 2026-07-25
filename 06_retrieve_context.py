"""
Step 6: Context Retrieval
---------------------------
Runs the hybrid retriever and packages the top results into a clean context
block for the LLM: dedupes near-identical chunks, caps chunks per chapter,
drops low-confidence results, and respects a word budget.
"""

import re
from importlib import import_module

vectors = import_module("04_vector_representation")

retrieve_top_k_hybrid = vectors.retrieve_top_k_hybrid


def build_context_package(
    query_text,
    k=10,
    word_budget=400,
    max_chunks=5,
    max_chunks_per_document=2,
    min_score_ratio=0.35,
    min_absolute_score=0.03,
):
    candidates = retrieve_top_k_hybrid(query_text, k=k)
    candidates = sorted(candidates, key=lambda row: row["score"], reverse=True)
    max_score = candidates[0]["score"] if candidates else 0

    selected, seen_texts, doc_counts, used_words = [], set(), {}, 0

    for row in candidates:
        if row["score"] < min_absolute_score:
            continue
        if max_score > 0 and row["score"] < max_score * min_score_ratio:
            continue

        normalized_text = re.sub(r"\s+", " ", row["chunk_text"]).strip().lower()
        if normalized_text in seen_texts:
            continue
        if doc_counts.get(row["document_id"], 0) >= max_chunks_per_document:
            continue

        chunk_words = len(row["chunk_text"].split())
        if selected and used_words + chunk_words > word_budget:
            continue

        selected.append(row)
        seen_texts.add(normalized_text)
        doc_counts[row["document_id"]] = doc_counts.get(row["document_id"], 0) + 1
        used_words += chunk_words

        if len(selected) >= max_chunks:
            break

    context_blocks = [
        f"[Source {i}] {row['title']} (Part {row['part']}, Chapter {row['document_id']})\n{row['chunk_text']}"
        for i, row in enumerate(selected, start=1)
    ]

    return {
        "query_text": query_text,
        "selected_chunks": selected,
        "context_text": "\n\n".join(context_blocks),
        "used_words": used_words,
    }


def build_context(question, **kwargs):
    """Convenience wrapper returning (context_text, selected_chunks)."""
    package = build_context_package(question, **kwargs)
    return package["context_text"], package["selected_chunks"]
