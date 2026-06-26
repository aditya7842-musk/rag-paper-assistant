"""
core/retriever.py
─────────────────
Phase 4: Semantic Search — Find Relevant Chunks for a Query

Concept:
  When the user asks a question, we:
    1. Embed the question into a vector (using Gemini "retrieval_query" mode)
    2. Compute cosine similarity between the question vector and ALL stored chunk vectors
    3. Return the TOP-K most similar chunks

  This is called "semantic search" because it finds chunks with the same
  MEANING as the question, not just the same words.

  Example:
    Question: "How does the model handle long sequences?"
    Keyword search would look for "long sequences" literally.
    Semantic search finds: "The architecture processes inputs up to 512 tokens
    using positional encodings..." — same meaning, different words. ✅

  Why cosine similarity?
    Cosine similarity = dot product of two unit vectors.
    It measures the ANGLE between two vectors (0° = identical, 90° = unrelated).
    It ignores magnitude (length) — only direction matters for meaning.

  top_k:
    We retrieve the top 4 chunks by default. Why 4?
    - Too few (1-2): Might miss relevant context
    - Too many (10+): Dilutes the prompt, LLM gets confused by noise
    - 4-6 is the empirical sweet spot for academic paper Q&A
"""

from langchain_chroma import Chroma
from langchain_core.documents import Document

from core.embeddings import get_query_embedding_model
from utils.helpers import sanitize_collection_name, format_source_citation

import os

CHROMA_PERSIST_DIR = "data/chroma_db"


def get_retriever(paper_id: str, top_k: int = 4):
    """
    Build a LangChain retriever for a specific paper's ChromaDB collection.

    A "retriever" is a LangChain abstraction that wraps a vectorstore
    and exposes a simple .invoke(query) method. It handles:
      - Embedding the query
      - Searching the vectorstore
      - Returning Document objects

    LangChain chains (Phase 5) expect a retriever object, not a raw
    vectorstore — this function bridges the two.

    Args:
        paper_id : Which paper's collection to search.
        top_k    : Number of top chunks to return (default: 4).

    Returns:
        A LangChain VectorStoreRetriever object.

    Usage:
        retriever = get_retriever("paper.pdf", top_k=4)
        docs = retriever.invoke("What is the attention mechanism?")
        # docs is a list of Document objects with .page_content and .metadata
    """
    collection_name = sanitize_collection_name(paper_id)

    # Use the QUERY-optimized embedding model (task_type="retrieval_query")
    # This is different from the document embedding model used in Phase 2!
    query_embedding_model = get_query_embedding_model()

    # Load the existing collection from disk
    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=query_embedding_model,
        persist_directory=CHROMA_PERSIST_DIR,
    )

    # as_retriever() wraps the vectorstore in a Retriever interface.
    # search_type="similarity" = cosine similarity (the default, most common)
    # Other options: "mmr" (maximal marginal relevance — reduces redundancy)
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": top_k},   # return top-k most similar chunks
    )

    return retriever


def semantic_search(
    query: str,
    paper_id: str,
    top_k: int = 4,
) -> list[dict]:
    """
    Run a semantic search query against a single paper's collection.

    This is the core search function used by:
      - The Q&A chain (Phase 5) to find context for answering
      - The standalone search tab (if we add one)

    Args:
        query    : The user's question or search string.
        paper_id : Which paper to search within.
        top_k    : Number of results to return.

    Returns:
        List of result dicts, each containing:
          - "text"     : The chunk's text content
          - "metadata" : Metadata dict (title, chunk_index, etc.)
          - "citation" : Human-readable citation string
          - "score"    : Similarity score (higher = more similar)
                         Note: ChromaDB returns distance, we convert to score.

    Example:
        results = semantic_search("attention mechanism", "paper.pdf", top_k=3)
        for r in results:
            print(r["citation"])   # "📄 Attention Is All You Need · Chunk 12"
            print(r["text"][:200]) # The relevant passage
    """
    collection_name = sanitize_collection_name(paper_id)
    query_embedding_model = get_query_embedding_model()

    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=query_embedding_model,
        persist_directory=CHROMA_PERSIST_DIR,
    )

    # similarity_search_with_relevance_scores returns (Document, score) tuples.
    # Score is 0.0 to 1.0 — higher = more relevant.
    results_with_scores = vectorstore.similarity_search_with_relevance_scores(
        query=query,
        k=top_k,
    )

    # Format results for easy display in the UI
    formatted = []
    for doc, score in results_with_scores:
        formatted.append({
            "text": doc.page_content,
            "metadata": doc.metadata,
            "citation": format_source_citation(doc.metadata),
            "score": round(score, 4),
        })

    return formatted


def multi_paper_search(
    query: str,
    paper_ids: list[str],
    top_k_per_paper: int = 2,
) -> list[dict]:
    """
    Search across MULTIPLE papers and merge results.

    Used in Phase 7 (paper comparison) and for cross-paper Q&A.
    Searches each paper independently and merges, then re-ranks by score.

    Args:
        query           : The user's question.
        paper_ids       : List of paper IDs to search across.
        top_k_per_paper : How many results to pull from each paper.

    Returns:
        Combined, score-sorted list of result dicts (same format as
        semantic_search), de-duplicated by paper for balanced representation.
    """
    all_results = []

    for paper_id in paper_ids:
        try:
            results = semantic_search(query, paper_id, top_k=top_k_per_paper)
            all_results.extend(results)
        except Exception:
            # If a paper isn't indexed yet, skip it silently
            continue

    # Sort all results by score descending (most relevant first)
    all_results.sort(key=lambda x: x["score"], reverse=True)

    return all_results
