# Remote Sensing & GIScience — RAG Assistant

A retrieval-augmented generation (RAG) assistant that answers questions about the book
*Remote Sensing and GIScience: Challenges and Future Directions*, grounded strictly in
the book's chapters and citing its sources.

## Pipeline

```
01_documents.py            -> extracts the 15 chapters from remote_sensing.pdf
02_preprocessing.py        -> cleans text (hyphenation, whitespace) + lexical normalizer
03_chunking.py              -> splits chapters into overlapping 120-word chunks (30 overlap)
04_vector_representation.py -> TF-IDF + all-MiniLM-L6-v2 embeddings, hybrid retrieval
05_create_chroma_store.py   -> persists chunk embeddings into a local Chroma vector store
06_retrieve_context.py      -> hybrid search + context filtering (dedup, per-chapter cap, word budget)
07_prompting.py              -> grounded citation-enforcing prompt + OpenRouter LLM call
streamlit_app.py             -> chat UI
```

Retrieval combines lexical (TF-IDF) and semantic (embeddings) search:
`score = 0.45 * semantic + 0.55 * lexical` (alpha chosen via an MRR sweep during development).

## Run locally

```bash
pip install -r requirements.txt

# 1) Build the cached data artifacts (chapters -> cleaned -> chunks)
python 01_documents.py
python 02_preprocessing.py
python 03_chunking.py

# 2) Build the vector store (downloads the embedding model on first run)
python 05_create_chroma_store.py

# 3) Add your API key locally
cp .env.example .env
# then edit .env and paste your real OPENROUTER_API_KEY

# 4) Run the app
streamlit run streamlit_app.py
```

## API key rules

- Never commit a real API key. `.env` is git-ignored.
- Locally: put your real key in `.env` (copied from `.env.example`).
- On Streamlit Cloud: go to your app -> **Manage app** -> **Secrets**, and add:

```toml
OPENROUTER_API_KEY = "your_openrouter_key_here"
OPENROUTER_MODEL = "openai/gpt-4o-mini"
```

## Deploying to Streamlit Cloud

1. Push this repo to GitHub (make sure `.env` is **not** included — check `.gitignore`).
2. Go to https://share.streamlit.io -> **New app** -> pick this repo -> main file: `streamlit_app.py`.
3. Add the secrets above under **Advanced settings -> Secrets** before deploying (or after, via Manage app -> Secrets).
4. Deploy. First boot will download the embedding model and build the vector store, so it may take a minute.
