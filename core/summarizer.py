"""
core/summarizer.py
──────────────────
Phase 6: Paper Summarization — Auto-generate structured summaries

Concept:
  A full research paper is 5,000–30,000 words. Nobody wants to read all
  of it just to understand what it's about. This module uses Gemini to
  produce three types of summaries:

    1. Quick Summary   — 3-5 bullet points, 30 seconds to read
    2. Detailed Summary — structured sections (problem, method, results, etc.)
    3. ELI5 Summary    — "Explain Like I'm 5" — plain English, no jargon

  The challenge: research papers are too long to fit in one LLM prompt.
  Solution: we use the chunks we already made in Phase 2.

Strategy — "Map-Reduce" Summarization:
  ┌─────────────────────────────────────────────────────────┐
  │  Full Paper Text (too long for one prompt)              │
  │       ↓                                                 │
  │  [Chunk 1] [Chunk 2] [Chunk 3] ... [Chunk N]           │
  │       ↓         ↓         ↓              ↓              │
  │  "Summarize this chunk" × N  (MAP phase)                │
  │       ↓         ↓         ↓              ↓              │
  │  mini-summary1  mini-summary2  ...  mini-summaryN       │
  │       ↓                                                 │
  │  "Combine these summaries into one" (REDUCE phase)      │
  │       ↓                                                 │
  │  Final Summary                                          │
  └─────────────────────────────────────────────────────────┘

  For shorter papers (< 8,000 chars) we skip map-reduce and use
  a single "stuff" approach — much faster.

  Why not just pass the full text?
    Gemini 1.5 Flash has a 1M token window — it COULD fit most papers.
    But very long contexts increase latency and cost. The chunk approach
    is more reliable and works for ALL papers regardless of length.
"""

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from utils.helpers import (
    get_llm_provider,
    get_gemini_api_key,
    get_groq_api_key
)


# ── Prompt Templates ──────────────────────────────────────────────────────

QUICK_SUMMARY_PROMPT = """You are an expert research paper analyst.
Read the following text from a research paper and produce a concise summary.

Format your response as:
**Paper:** [Paper title or topic in one line]
**Problem:** [The problem being solved — 1 sentence]
**Solution:** [The proposed approach — 1-2 sentences]
**Key Results:** [Main findings — 2-3 bullet points]
**Impact:** [Why this matters — 1 sentence]

Paper text:
{text}

Structured Summary:"""


DETAILED_SUMMARY_PROMPT = """You are an expert AI/ML research assistant.
Read the following research paper text and produce a comprehensive structured summary.

Use the following structure:

## 🎯 Problem Statement
What problem does this paper address? What gap in existing research does it fill?

## 💡 Proposed Solution / Methodology
What is the core approach? What architecture, algorithm, or framework is proposed?

## 🧪 Experiments & Datasets
What datasets were used? What baselines were compared against?

## 📊 Results & Performance
What were the key quantitative results? What metrics were reported?

## 🌟 Key Contributions
List the 3-5 most important contributions of this paper.

## ⚠️ Limitations
What limitations do the authors acknowledge?

## 🔮 Future Work
What directions do the authors suggest for future research?

Paper text:
{text}

Comprehensive Summary:"""


ELI5_PROMPT = """You are a brilliant teacher who can explain complex research to anyone.
Read the following academic paper text and explain it in simple, everyday language that
a high school student could understand. Avoid technical jargon — if you must use a term,
explain it immediately.

Use an engaging, conversational tone with analogies and examples.
Structure your explanation as:
- What problem were they trying to solve? (use a real-world analogy)
- What did they invent/discover?
- Why does it matter to regular people?
- One cool fact or surprising finding

Paper text:
{text}

Simple Explanation:"""


CHUNK_MINI_SUMMARY_PROMPT = """Summarize the following passage from a research paper in 2-3 sentences.
Focus on the key technical content and findings. Be concise.

Passage:
{text}

Summary:"""


def _get_llm(temperature: float = 0.3):
    """
    Return the selected LLM (Gemini or Groq) configured for summarization.
    """
    provider = get_llm_provider()

    if provider == "Groq":
        api_key = get_groq_api_key()
        if not api_key:
            raise ValueError("GROQ_API_KEY not found. Please add it to your .env file or input it in the UI sidebar.")
        return ChatGroq(
            model="llama-3.1-70b-versatile",
            groq_api_key=api_key,
            temperature=temperature,
            max_tokens=2048,
        )
    else:
        api_key = get_gemini_api_key()
        if not api_key:
            raise ValueError("GEMINI_API_KEY not found. Please add it to your .env file or input it in the UI sidebar.")
        return ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=api_key,
            temperature=temperature,
            max_output_tokens=2048,   # summaries can be longer than Q&A answers
        )


def _select_representative_chunks(
    chunks: list[dict],
    max_chars: int = 12_000,
) -> str:
    """
    Select a representative sample of chunks from across the paper.

    For summarization, we want coverage of the WHOLE paper, not just
    the top-matching chunks. We take chunks from the beginning, middle,
    and end to capture: abstract/intro, methodology, and results/conclusion.

    Args:
        chunks   : List of chunk dicts (from session_state.papers[id]["chunks"])
        max_chars: Maximum total characters to include (to stay within LLM limits)

    Returns:
        A single formatted string of selected chunk texts.
    """
    if not chunks:
        return ""

    n = len(chunks)

    if n <= 10:
        # Small paper — use all chunks
        selected = chunks
    else:
        # Larger paper — sample from beginning (30%), middle (40%), end (30%)
        n_start  = max(1, int(n * 0.30))
        n_mid    = max(1, int(n * 0.40))
        n_end    = max(1, int(n * 0.30))

        mid_start = n // 2 - n_mid // 2

        start_chunks = chunks[:n_start]
        mid_chunks   = chunks[mid_start : mid_start + n_mid]
        end_chunks   = chunks[n - n_end:]

        selected = start_chunks + mid_chunks + end_chunks

    # Build the combined text, stopping when we hit max_chars
    combined = []
    total_chars = 0
    for chunk in selected:
        text = chunk["text"] if isinstance(chunk, dict) else chunk
        if total_chars + len(text) > max_chars:
            # Add partial chunk to fill up to max
            remaining = max_chars - total_chars
            if remaining > 100:
                combined.append(text[:remaining])
            break
        combined.append(text)
        total_chars += len(text)

    return "\n\n---\n\n".join(combined)


def generate_quick_summary(chunks: list[dict]) -> str:
    """
    Generate a short, structured 5-point summary of the paper.

    Args:
        chunks: List of chunk dicts from session_state.papers[id]["chunks"]

    Returns:
        Markdown-formatted summary string.
    """
    llm    = _get_llm(temperature=0.2)
    prompt = ChatPromptTemplate.from_template(QUICK_SUMMARY_PROMPT)
    parser = StrOutputParser()

    # Build the chain using LCEL pipe operator
    chain = prompt | llm | parser

    # Select representative text from across the paper
    paper_text = _select_representative_chunks(chunks, max_chars=10_000)

    return chain.invoke({"text": paper_text})


def generate_detailed_summary(chunks: list[dict]) -> str:
    """
    Generate a comprehensive multi-section academic summary.

    Sections: Problem, Methodology, Experiments, Results,
              Contributions, Limitations, Future Work.

    Args:
        chunks: List of chunk dicts.

    Returns:
        Markdown-formatted detailed summary string.
    """
    llm    = _get_llm(temperature=0.3)
    prompt = ChatPromptTemplate.from_template(DETAILED_SUMMARY_PROMPT)
    parser = StrOutputParser()

    chain = prompt | llm | parser

    # Use more text for detailed summary (up to 14k chars)
    paper_text = _select_representative_chunks(chunks, max_chars=14_000)

    return chain.invoke({"text": paper_text})


def generate_eli5_summary(chunks: list[dict]) -> str:
    """
    Generate an "Explain Like I'm 5" plain-English summary.

    No jargon. Uses analogies. Perfect for sharing with non-technical people
    or for quickly getting the gist of a paper in an unfamiliar domain.

    Args:
        chunks: List of chunk dicts.

    Returns:
        Conversational summary string.
    """
    llm    = _get_llm(temperature=0.5)   # Higher temp = more creative/natural
    prompt = ChatPromptTemplate.from_template(ELI5_PROMPT)
    parser = StrOutputParser()

    chain = prompt | llm | parser

    paper_text = _select_representative_chunks(chunks, max_chars=8_000)

    return chain.invoke({"text": paper_text})
