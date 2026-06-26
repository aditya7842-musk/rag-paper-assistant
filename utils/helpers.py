"""
utils/helpers.py
────────────────
Shared small utility functions used across multiple modules.

Keeping these here avoids duplication and keeps core/ modules focused
on their single responsibility.
"""

import re


def truncate(text: str, max_chars: int = 300) -> str:
    """
    Truncate a string and add ellipsis if it exceeds max_chars.

    Used in the UI to show chunk previews without overflowing.

    Args:
        text     : Input string.
        max_chars: Maximum characters before truncation.

    Returns:
        Truncated string ending with '…' if truncated.
    """
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "…"


def sanitize_collection_name(name: str) -> str:
    """
    Convert a filename into a valid ChromaDB collection name.

    ChromaDB collection names must:
      - Be 3–63 characters long
      - Start and end with a letter or digit
      - Contain only letters, digits, underscores, or hyphens
      - Not contain two consecutive periods

    Args:
        name: Raw name string (e.g., a PDF filename like "my paper (2024).pdf").

    Returns:
        A valid ChromaDB collection name string.

    Examples:
        "attention is all you need.pdf" → "attention_is_all_you_need"
        "2401.12345v1.pdf"              → "paper_2401_12345v1"
    """
    # Remove file extension
    name = re.sub(r"\.[^.]+$", "", name)

    # Replace spaces and special characters with underscores
    name = re.sub(r"[^a-zA-Z0-9_-]", "_", name)

    # Collapse multiple consecutive underscores
    name = re.sub(r"_+", "_", name)

    # Strip leading/trailing underscores
    name = name.strip("_")

    # Must start with a letter — prefix if it starts with a digit
    if name and name[0].isdigit():
        name = "paper_" + name

    # ChromaDB max length is 63 characters
    name = name[:63]

    # Fallback for empty names
    if not name:
        name = "paper"

    return name.lower()


def format_source_citation(metadata: dict, chunk_index: int = None) -> str:
    """
    Format a human-readable source citation string from chunk metadata.

    Used in Phase 5 (Q&A) to display where an answer came from.

    Args:
        metadata   : Metadata dict attached to a ChromaDB chunk.
        chunk_index: Optional chunk number for reference.

    Returns:
        Formatted citation string.

    Example:
        → "📄 Attention Is All You Need · Chunk 12"
    """
    title = metadata.get("title", metadata.get("file_name", "Unknown Paper"))
    chunk_num = metadata.get("chunk_index", chunk_index)

    if chunk_num is not None:
        return f"📄 {title} · Chunk {chunk_num}"
    return f"📄 {title}"


# ── LLM Provider & Secrets Helpers ────────────────────────────────────────
import os
import streamlit as st

def get_llm_provider() -> str:
    """
    Get the active LLM provider choice ("Gemini" or "Groq").
    Checked dynamically from streamlit session state with env fallback.
    """
    try:
        if "llm_provider" in st.session_state:
            return st.session_state["llm_provider"]
    except Exception:
        pass
    return os.environ.get("LLM_PROVIDER", "Gemini")


def get_gemini_api_key() -> str:
    """
    Get the active Gemini API key from session state or environment variables.
    """
    try:
        if "gemini_api_key" in st.session_state and st.session_state["gemini_api_key"].strip():
            return st.session_state["gemini_api_key"].strip()
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY", "")


def get_groq_api_key() -> str:
    """
    Get the active Groq API key from session state or environment variables.
    """
    try:
        if "groq_api_key" in st.session_state and st.session_state["groq_api_key"].strip():
            return st.session_state["groq_api_key"].strip()
    except Exception:
        pass
    return os.environ.get("GROQ_API_KEY", "")
