"""
Step 5: Vector Store
----------------------
Persists the chunk embeddings from step 4 into a local Chroma vector store,
so the collection can be reloaded without recomputing embeddings every run.
"""

from importlib import import_module
from pathlib import Path

import chromadb
from chromadb.config import Settings

vectors = import_module("04_vector_representation")

DB_PATH = Path(__file__).parent / "chroma_db"
COLLECTION_NAME = "remote_sensing_book"


def create_vector_store():
    client = chromadb.PersistentClient(
        path=str(DB_PATH),
        settings=Settings(anonymized_telemetry=False),
    )
    collection = client.get_or_create_collection(COLLECTION_NAME)

    collection.upsert(
        ids=[chunk["chunk_id"] for chunk in vectors.chunks],
        documents=[chunk["chunk_text"] for chunk in vectors.chunks],
        metadatas=[
            {
                "document_id": chunk["document_id"],
                "title": chunk["title"],
                "part": chunk["part"],
                "part_name": chunk["part_name"],
            }
            for chunk in vectors.chunks
        ],
        embeddings=vectors.chunk_embeddings.tolist(),
    )
    return collection


def get_collection():
    client = chromadb.PersistentClient(
        path=str(DB_PATH),
        settings=Settings(anonymized_telemetry=False),
    )
    return client.get_or_create_collection(COLLECTION_NAME)


if __name__ == "__main__":
    create_vector_store()
    print(f"Chroma vector store created at {DB_PATH} ({len(vectors.chunks)} chunks).")
