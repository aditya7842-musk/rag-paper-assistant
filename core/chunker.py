"""
core/chunker.py
───────────────
Phase 2: Text Chunking

Concept:
  An LLM can only read a limited amount of text at once (its "context window").
  A full research paper can be 30,000+ words — way too long to pass directly.
  Chunking breaks the paper into smaller, overlapping pieces so that:
    1. Each chunk fits inside the embedding model's token limit.
    2. Overlapping chunks preserve context at boundaries (so a sentence
       that spans two chunks isn't cut off and lost).

Why RecursiveCharacterTextSplitter?
  LangChain has multiple splitters. This one tries to split on:
    "\n\n" first (paragraph breaks — ideal for papers)
    "\n"   second (line breaks)
    " "    third  (word boundaries)
    ""     last   (character-level fallback)
  It goes from coarsest to finest, keeping semantic meaning intact.

Key Parameters:
  chunk_size    — max characters per chunk  (default: 1000)
  chunk_overlap — characters shared between adjacent chunks (default: 200)

Example:
  Paper text: "...neural networks learn representations. Deep learning..."
  Chunk 1:  "...neural networks learn representations."
  Chunk 2:  "representations. Deep learning..."   ← 'representations.' repeated
  The overlap ensures the retriever doesn't miss context at boundaries.
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter
from typing import List


def chunk_text(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> List[str]:
    """
    Split a long text string into overlapping chunks.

    Args:
        text         : Full extracted text from a PDF (one big string).
        chunk_size   : Maximum number of characters per chunk.
        chunk_overlap: Number of characters to repeat at start of next chunk.

    Returns:
        List of text chunk strings.

    Note:
        chunk_size=1000 ≈ 250 tokens (1 token ≈ 4 chars).
        Gemini's embedding model supports up to 2048 tokens per input,
        so we are safely within limits.
    """
    # ── Step 1: Create the splitter ───────────────────────────────────────
    # separators are tried in order — paragraph breaks first, then lines,
    # then words, then characters (last resort).
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],  # priority order
        length_function=len,                 # count characters (not tokens)
    )

    # ── Step 2: Split the text ────────────────────────────────────────────
    # split_text() returns a plain list of strings.
    # (create_documents() would return LangChain Document objects with metadata
    #  — we use that in vector_store.py where we need metadata.)
    chunks = splitter.split_text(text)

    return chunks


def chunk_document_with_metadata(
    text: str,
    metadata: dict,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> List[dict]:
    """
    Split text AND attach metadata to every chunk.

    This version is used when storing to ChromaDB, because ChromaDB
    needs to know WHICH paper each chunk came from (for citations).

    Args:
        text     : Full paper text.
        metadata : Dict with keys like "title", "file_name", "paper_id".
        chunk_size, chunk_overlap: same as above.

    Returns:
        List of dicts, each with keys:
          - "text"     : the chunk string
          - "metadata" : the metadata dict (same for all chunks of this paper)
    """
    # Get the raw text chunks
    chunks = chunk_text(text, chunk_size, chunk_overlap)

    # Wrap each chunk with its metadata
    # metadata tells ChromaDB "this chunk belongs to paper X"
    result = []
    for i, chunk in enumerate(chunks):
        result.append({
            "text": chunk,
            "metadata": {
                **metadata,             # spread all paper-level metadata
                "chunk_index": i,       # which chunk number (0-based)
                "total_chunks": len(chunks),
            },
        })

    return result


def get_chunk_stats(chunks: List[str]) -> dict:
    """
    Return basic statistics about the chunks for display in the UI.

    Args:
        chunks: List of chunk strings.

    Returns:
        Dict with count, avg_length, min_length, max_length.
    """
    if not chunks:
        return {"count": 0, "avg_length": 0, "min_length": 0, "max_length": 0}

    lengths = [len(c) for c in chunks]

    return {
        "count": len(chunks),
        "avg_length": int(sum(lengths) / len(lengths)),
        "min_length": min(lengths),
        "max_length": max(lengths),
    }
