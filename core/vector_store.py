"""
core/vector_store.py
────────────────────
Phase 3: ChromaDB Vector Store — Persist & Retrieve Embeddings

Concept:
  After we chunk a paper and generate embeddings (Phase 2), we need
  somewhere to STORE those vectors permanently so they survive between
  app sessions. That's ChromaDB's job.

  Think of ChromaDB like a special database where instead of searching
  by exact keywords, you search by MEANING (semantic similarity).

  Architecture:
    ┌─────────────────────────────────────────────────────────────┐
    │  ChromaDB (persisted to disk at data/chroma_db/)            │
    │                                                             │
    │  Collection: "paper_attention_is_all_you_need"              │
    │  ┌──────────────────────────────────────────────────────┐   │
    │  │ id: "chunk_0"  vector: [0.12, -0.85, ...]            │   │
    │  │ id: "chunk_1"  vector: [0.11, -0.82, ...]            │   │
    │  │ id: "chunk_2"  vector: [0.91,  0.22, ...]            │   │
    │  │ ...                                                  │   │
    │  └──────────────────────────────────────────────────────┘   │
    │                                                             │
    │  Collection: "paper_bert_paper"                             │
    │  └── (another paper's chunks)                               │
    └─────────────────────────────────────────────────────────────┘

  Each paper gets its OWN collection (named by paper ID).
  This makes it easy to:
    - Search within one paper (Phase 4 single-paper Q&A)
    - Search across all papers (Phase 4 multi-paper search)
    - Delete a paper's index without affecting others

Why ChromaDB?
  - Runs 100% locally — no API key, no server, no cost
  - Persists to disk automatically (unlike FAISS which needs manual save)
  - Has a clean Python API that integrates perfectly with LangChain
  - Supports metadata filtering (e.g., search only in "paper X")
  - Good enough for tens of thousands of chunks (plenty for a portfolio)

Disk layout after running:
  data/chroma_db/
  └── <uuid>/          ← ChromaDB internal storage (don't touch manually)
      ├── chroma.sqlite3
      └── data_level0.bin
"""

import os
from langchain_chroma import Chroma
from langchain_core.documents import Document

from core.embeddings import get_embedding_model
from utils.helpers import sanitize_collection_name

# ── Where ChromaDB stores its data on disk ────────────────────────────────
CHROMA_PERSIST_DIR = "data/chroma_db"


def get_or_create_collection(paper_id: str) -> Chroma:
    """
    Get an existing ChromaDB collection for a paper, or create a new one.

    This is the main entry point for vector store operations.
    LangChain's Chroma class handles both creation and retrieval —
    if the collection exists on disk, it loads it; otherwise creates it.

    Args:
        paper_id: Unique identifier for the paper (we use the filename).

    Returns:
        A LangChain Chroma vectorstore object ready for add/search.
    """
    # Convert the paper filename to a valid ChromaDB collection name
    # e.g., "attention is all you need.pdf" → "attention_is_all_you_need"
    collection_name = sanitize_collection_name(paper_id)

    # Get the Gemini embedding model (used to embed both docs and queries)
    embedding_model = get_embedding_model()

    # Chroma() will:
    #   1. Create the persist directory if it doesn't exist
    #   2. Load the existing collection from disk if it exists
    #   3. Create a brand-new empty collection if it doesn't exist
    # persist_directory tells Chroma where to save data between sessions
    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=embedding_model,
        persist_directory=CHROMA_PERSIST_DIR,
    )

    return vectorstore


def index_paper(paper_id: str, chunks: list[dict]) -> Chroma:
    """
    Embed all chunks of a paper and store them in ChromaDB.

    This function:
      1. Converts chunk dicts → LangChain Document objects
      2. Calls Chroma.from_documents() which:
         a. Sends all text to Gemini embedding API
         b. Stores vectors + metadata + text in ChromaDB on disk

    Args:
        paper_id : Unique paper identifier (used as collection name).
        chunks   : List of dicts from chunk_document_with_metadata().
                   Each dict has keys: "text" (str) and "metadata" (dict).

    Returns:
        The populated Chroma vectorstore object.

    Note:
        Gemini free tier allows 1,500 embedding requests/day.
        A 20-page paper generates ~60 chunks → well within limits.
        If you hit rate limits, add time.sleep(0.5) between batches.
    """
    collection_name = sanitize_collection_name(paper_id)
    embedding_model = get_embedding_model()

    # ── Step 1: Convert chunk dicts to LangChain Document objects ─────────
    # LangChain's Document has two fields:
    #   page_content : the text string
    #   metadata     : dict of arbitrary key-value pairs
    # ChromaDB stores BOTH the text and the metadata alongside the vector.
    # The metadata is critical — it's how we show citations ("from page 3 of paper X")
    documents = [
        Document(
            page_content=chunk["text"],
            metadata=chunk["metadata"],
        )
        for chunk in chunks
    ]

    # ── Step 2: Generate unique IDs for each chunk ────────────────────────
    # ChromaDB requires unique string IDs for each stored item.
    # We use "paper_id::chunk_N" to make them human-readable and unique.
    safe_name = sanitize_collection_name(paper_id)
    ids = [f"{safe_name}::chunk_{i}" for i in range(len(documents))]

    # ── Step 3: Embed and store in one call ───────────────────────────────
    # Chroma.from_documents() does all the heavy lifting:
    #   - Calls embedding_model.embed_documents() on all page_content strings
    #   - Stores (vector, text, metadata, id) tuples in the SQLite database
    #   - Persists to disk automatically
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embedding_model,
        collection_name=collection_name,
        persist_directory=CHROMA_PERSIST_DIR,
        ids=ids,
    )

    return vectorstore


def load_collection(paper_id: str) -> Chroma:
    """
    Load a previously indexed paper's collection from disk.

    Used when the app restarts — no need to re-embed, just reload
    the persisted vectors from data/chroma_db/.

    Args:
        paper_id: The paper's unique identifier.

    Returns:
        Chroma vectorstore loaded from disk.

    Raises:
        ValueError if the collection doesn't exist on disk yet.
    """
    collection_name = sanitize_collection_name(paper_id)
    embedding_model = get_embedding_model()

    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=embedding_model,
        persist_directory=CHROMA_PERSIST_DIR,
    )

    # Verify the collection actually has data
    count = vectorstore._collection.count()
    if count == 0:
        raise ValueError(
            f"Collection '{collection_name}' exists but is empty. "
            f"Please re-index the paper."
        )

    return vectorstore


def collection_exists(paper_id: str) -> bool:
    """
    Check whether a paper has already been indexed in ChromaDB.

    Used in app.py to show "Already indexed ✓" vs "Index Paper" button.
    Avoids re-embedding the same paper when the app restarts.

    Args:
        paper_id: The paper's unique identifier.

    Returns:
        True if the collection exists and has at least one chunk.
    """
    try:
        collection_name = sanitize_collection_name(paper_id)
        embedding_model = get_embedding_model()

        vectorstore = Chroma(
            collection_name=collection_name,
            embedding_function=embedding_model,
            persist_directory=CHROMA_PERSIST_DIR,
        )
        # _collection.count() returns number of stored documents
        return vectorstore._collection.count() > 0

    except Exception:
        return False


def delete_collection(paper_id: str) -> bool:
    """
    Delete a paper's entire collection from ChromaDB.

    Useful for "Remove Paper" functionality in the UI or
    for re-indexing a paper after re-upload.

    Args:
        paper_id: The paper's unique identifier.

    Returns:
        True if successfully deleted, False if collection didn't exist.
    """
    try:
        collection_name = sanitize_collection_name(paper_id)
        embedding_model = get_embedding_model()

        vectorstore = Chroma(
            collection_name=collection_name,
            embedding_function=embedding_model,
            persist_directory=CHROMA_PERSIST_DIR,
        )
        # delete_collection() removes all data for this collection from disk
        vectorstore.delete_collection()
        return True

    except Exception:
        return False


def get_collection_info(paper_id: str) -> dict:
    """
    Return stats about a stored collection (chunk count, collection name).

    Used in the UI to display indexing status per paper.

    Args:
        paper_id: The paper's unique identifier.

    Returns:
        Dict with "collection_name", "chunk_count", "exists" keys.
    """
    collection_name = sanitize_collection_name(paper_id)

    if not collection_exists(paper_id):
        return {
            "collection_name": collection_name,
            "chunk_count": 0,
            "exists": False,
        }

    embedding_model = get_embedding_model()
    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=embedding_model,
        persist_directory=CHROMA_PERSIST_DIR,
    )

    return {
        "collection_name": collection_name,
        "chunk_count": vectorstore._collection.count(),
        "exists": True,
    }
