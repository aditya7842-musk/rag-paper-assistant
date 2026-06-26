"""
core/pdf_processor.py
─────────────────────
Phase 1: PDF Upload & Text Extraction

Responsibility:
  Given a PDF file path, extract all readable text from every page,
  clean it up, and return it as a single string along with metadata
  (title, page count, file name).

Why PyMuPDF (fitz)?
  - Handles multi-column academic papers better than pdfplumber/pypdf
  - Extracts text in reading order
  - Very fast even for 100+ page papers
"""

import fitz  # PyMuPDF — imported as "fitz" (historical name)
import re
import os
from pathlib import Path


def extract_text_from_pdf(file_path: str) -> dict:
    """
    Open a PDF and extract all text from every page.

    Args:
        file_path: Absolute or relative path to the PDF file.

    Returns:
        A dict with keys:
          - "text"       : full extracted text (str)
          - "page_count" : number of pages (int)
          - "file_name"  : original filename (str)
          - "title"      : PDF metadata title if available (str)
          - "pages"      : list of per-page text strings (List[str])
    """
    # ── Step 1: Open the PDF ──────────────────────────────────────────────
    # fitz.open() returns a Document object.
    # It handles encrypted-but-no-password and corrupt pages gracefully.
    doc = fitz.open(file_path)

    # ── Step 2: Extract per-page text ─────────────────────────────────────
    # page.get_text("text") returns plain text in reading order.
    # We keep per-page text so we can show citations like "Page 3".
    pages_text = []
    for page in doc:
        raw = page.get_text("text")          # extract raw text from one page
        cleaned = _clean_text(raw)           # remove noise (see helper below)
        pages_text.append(cleaned)

    # ── Step 3: Join all pages into one big string ─────────────────────────
    full_text = "\n\n".join(pages_text)

    # ── Step 4: Pull metadata from the PDF header ─────────────────────────
    # Many academic PDFs embed a title in their metadata.
    metadata = doc.metadata or {}
    title = metadata.get("title", "") or Path(file_path).stem  # fallback to filename

    doc.close()  # Always close to release the file handle

    return {
        "text": full_text,
        "page_count": len(pages_text),
        "file_name": os.path.basename(file_path),
        "title": title,
        "pages": pages_text,   # list of strings, one per page
    }


def _clean_text(text: str) -> str:
    """
    Remove common noise from academic PDF text.

    PDFs often contain:
      - Hyphenated line-breaks: "rein-\nforcement" → "reinforcement"
      - Excessive blank lines from column separators
      - Header/footer garbage like page numbers floating alone

    Args:
        text: Raw text string from one PDF page.

    Returns:
        Cleaned text string.
    """
    # Fix hyphenated word-breaks common in two-column papers
    # e.g., "transfor-\nmer" → "transformer"
    text = re.sub(r"-\n", "", text)

    # Collapse multiple consecutive blank lines into one
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Remove lines that are just a single number (page numbers in footer)
    text = re.sub(r"^\d+\s*$", "", text, flags=re.MULTILINE)

    # Strip leading/trailing whitespace
    text = text.strip()

    return text


def save_uploaded_file(uploaded_file, save_dir: str = "data/uploads") -> str:
    """
    Save a Streamlit UploadedFile object to disk.

    Streamlit gives you an in-memory file object (like BytesIO).
    We must write it to disk because PyMuPDF needs a real file path.

    Args:
        uploaded_file : Streamlit's UploadedFile object
        save_dir      : Directory where PDFs will be saved

    Returns:
        Absolute path to the saved file (str)
    """
    # Create the uploads directory if it doesn't exist yet
    os.makedirs(save_dir, exist_ok=True)

    # Build the full save path using the original filename
    save_path = os.path.join(save_dir, uploaded_file.name)

    # Write the bytes from Streamlit's in-memory file to disk
    with open(save_path, "wb") as f:
        f.write(uploaded_file.getbuffer())  # getbuffer() returns raw bytes

    return save_path
