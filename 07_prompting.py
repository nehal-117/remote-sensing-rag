"""
Step 7: Prompting
--------------------
Builds a grounded, citation-enforcing prompt from the retrieved context and
sends it to an LLM through OpenRouter.

The API key is never hard-coded here. It is read from a local .env file
(for local runs) or from Streamlit secrets (for the deployed app) - see
streamlit_app.py.
"""

import os
from importlib import import_module

from dotenv import load_dotenv
from openai import OpenAI

retrieve_context = import_module("06_retrieve_context")
build_context = retrieve_context.build_context

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")


def build_prompt(query, context_text):
    return f"""You are a grounded research assistant answering questions strictly from the provided book excerpts.

Rules:
1. Use ONLY the provided context. Never add outside knowledge or assumptions.
2. If the context is not enough to answer, say so clearly.
3. Cite the exact [Source N] labels you used.
4. Output exactly two sections:
   Answer: <your grounded answer, with inline [Source N] citations>
   Sources: <list the source numbers you used>

Question:
{query}

Context:
{context_text}
"""


def ask_openrouter(prompt, temperature=0):
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=OPENROUTER_API_KEY,
    )
    response = client.chat.completions.create(
        model=OPENROUTER_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
    )
    return response.choices[0].message.content


def answer_question(question):
    context_text, sources = build_context(question)

    if not context_text:
        return "The provided sources do not contain enough information to answer this question.", sources

    if not OPENROUTER_API_KEY:
        return "Missing OPENROUTER_API_KEY. Set it in .env (local) or Streamlit secrets (deployed).", sources

    prompt = build_prompt(question, context_text)
    answer = ask_openrouter(prompt)
    return answer, sources
