"""
Streamlit UI
--------------
Simple chat-style UI for the Remote Sensing & GIScience book RAG assistant.

The real OpenRouter API key is never stored in this repo. Locally it is read
from a .env file; on Streamlit Cloud it is read from Streamlit secrets
(Manage app -> Secrets).
"""

from importlib import import_module

import streamlit as st

rag = import_module("07_prompting")

# Prefer Streamlit secrets when deployed (falls back silently for local runs).
try:
    if not rag.OPENROUTER_API_KEY:
        rag.OPENROUTER_API_KEY = st.secrets.get("OPENROUTER_API_KEY", "")
    rag.OPENROUTER_MODEL = st.secrets.get("OPENROUTER_MODEL", rag.OPENROUTER_MODEL)
except Exception:
    pass

st.set_page_config(page_title="Remote Sensing & GIScience RAG Assistant", page_icon="🛰️")
st.title("🛰️ Remote Sensing & GIScience RAG Assistant")
st.caption(
    "Ask a question about the book *Remote Sensing and GIScience: Challenges and Future "
    "Directions*. Answers are grounded strictly in the retrieved chapters and cite their sources."
)

if not rag.OPENROUTER_API_KEY:
    st.warning(
        "No OPENROUTER_API_KEY found. Add it to a local .env file, or to Streamlit "
        "secrets when deployed, to get real answers.",
        icon="⚠️",
    )

question = st.text_area("Your question", placeholder="e.g. How was the flood impact assessed in the Alaknanda and Mandakini valleys?")

if st.button("Ask", type="primary") and question.strip():
    with st.spinner("Retrieving context and generating an answer..."):
        answer, sources = rag.answer_question(question)

    st.markdown("### Answer")
    st.write(answer)

    if sources:
        with st.expander(f"📚 Sources used ({len(sources)})"):
            for i, source in enumerate(sources, start=1):
                st.markdown(
                    f"**[Source {i}] {source['title']}** — Part {source['part']}, "
                    f"Chapter {source['document_id']} (score: {source['score']:.3f})"
                )
                st.write(source["chunk_text"])
                st.divider()
