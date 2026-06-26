"""
core/embeddings.py
──────────────────
Phase 2: Generating Embeddings with Gemini

Concept:
  An "embedding" is a list of numbers (a vector) that represents the
  MEANING of a piece of text. Similar texts get similar vectors.

  Example:
    "neural networks learn features"  → [0.12, -0.85, 0.33, ...]  ← 768 numbers
    "deep learning extracts patterns" → [0.11, -0.82, 0.31, ...]  ← very close!
    "pizza recipe with cheese"        → [0.91,  0.22, -0.67, ...] ← far away

  ChromaDB stores these vectors. When you ask a question, we embed
  the question and find the NEAREST stored vectors — those are the
  most relevant paper chunks.

Why Gemini's embedding model?
  - Free tier: 1,500 requests/day
  - Model: "models/text-embedding-004" (768 dimensions)
  - No separate API key — same GEMINI_API_KEY you already have
  - Outperforms many open-source models on retrieval benchmarks

Dimension:
  768 numbers per chunk. A paper with 50 chunks → 50 × 768 = 38,400 numbers
  stored in ChromaDB. Very manageable on a laptop.
"""
"""
core/embeddings.py
──────────────────
Handles Gemini embedding generation for document chunks and user queries.
"""

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from utils.helpers import get_gemini_api_key


EMBEDDING_MODEL = "models/gemini-embedding-001"


def get_embedding_model() -> GoogleGenerativeAIEmbeddings:
    """
    Embedding model for storing document chunks.
    """

    api_key = get_gemini_api_key()

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY not found.\n"
            "Create a .env file containing:\n"
            "GEMINI_API_KEY=your_api_key"
        )

    return GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=api_key,
        task_type="retrieval_document",
    )


def get_query_embedding_model() -> GoogleGenerativeAIEmbeddings:
    """
    Embedding model for user questions.
    """

    api_key = get_gemini_api_key()

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY not found.\n"
            "Create a .env file containing:\n"
            "GEMINI_API_KEY=your_api_key"
        )

    return GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=api_key,
        task_type="retrieval_query",
    )


def embed_texts(
    texts: list[str],
    model: GoogleGenerativeAIEmbeddings,
) -> list[list[float]]:
    """
    Convert text into embeddings.
    """

    return model.embed_documents(texts)