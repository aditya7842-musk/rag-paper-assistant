"""
core/rag_chain.py
─────────────────
Phase 5: RAG Q&A Chain — Answer Questions with Source Citations

Concept:
  RAG = Retrieval-Augmented Generation. The full pipeline is:

    User Question
         │
         ▼
    [Retriever]  ──► Find top-K relevant chunks from ChromaDB
         │
         ▼
    [Prompt]     ──► Combine question + retrieved chunks into a prompt
         │
         ▼
    [Gemini LLM] ──► Read the prompt and generate a grounded answer
         │
         ▼
    [Response]   ──► Answer text + source citations shown in the UI

  Why does this prevent hallucination?
    Without RAG, Gemini answers from its training data (which may not
    include your paper, or may "remember" it wrong).
    With RAG, the prompt FORCES Gemini to read the actual chunks before
    answering. The prompt says "only use the context below to answer".

Modern LangChain (v1.x) — LCEL Style:
  Older LangChain used chain classes (RetrievalQA, ConversationalRetrievalChain).
  Modern LangChain uses LCEL — LangChain Expression Language.
  LCEL uses the pipe operator (|) to compose steps:

    chain = prompt | llm | output_parser

  This is more readable, debuggable, and flexible than the old class-based API.
  Interviewers love it when you know LCEL — it shows you're up to date.

The RAG LCEL chain:
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()

  - retriever       : fetches relevant chunks from ChromaDB
  - RunnablePassthrough() : passes the question through unchanged
  - prompt          : combines context + question into a text prompt
  - llm             : Gemini generates the answer
  - StrOutputParser(): extracts the text string from the LLM response object
"""

import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from langchain_core.documents import Document

from core.retriever import get_retriever
from utils.helpers import (
    format_source_citation,
    get_llm_provider,
    get_gemini_api_key,
    get_groq_api_key
)


# ── The RAG Prompt Template ────────────────────────────────────────────────
# This is the most important design decision in the entire RAG system.
# The prompt:
#   1. Sets a persona (expert AI research assistant)
#   2. Injects the retrieved context chunks as {context}
#   3. Injects the user's question as {question}
#   4. Instructs the model to stay grounded in the context
#   5. Tells it how to handle unanswerable questions

RAG_PROMPT_TEMPLATE = """You are an expert AI research assistant helping users understand academic research papers.

You have been given the following context passages extracted directly from the research paper.
Use ONLY the information provided in the context to answer the question.
If the answer is not found in the context, say "I couldn't find specific information about this in the provided paper sections."

Do NOT make up information or use knowledge outside the provided context.

When answering:
- Be precise and technical when needed
- Use bullet points for complex explanations
- Reference specific details from the context
- Keep your answer focused and relevant

Context from the paper:
{context}

Question: {question}

Answer:"""


def _format_docs(docs: list[Document]) -> str:
    """
    Convert a list of LangChain Document objects into a single context string.

    Each document's page_content is joined with double newlines.
    This formatted string is what gets injected into {context} in the prompt.

    Args:
        docs: List of Document objects returned by the retriever.

    Returns:
        Single string with all chunk texts joined by separator lines.

    Example:
        docs = [Document(page_content="Attention is..."), Document(page_content="We use...")]
        → "Attention is...\n\n---\n\nWe use..."
    """
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


def get_llm(temperature: float = 0.1):
    """
    Create and return the selected LLM instance (Gemini or Groq).

    Args:
        temperature: Controls randomness. 0.0 = deterministic, 1.0 = creative.

    Returns:
        An configured LLM instance (ChatGoogleGenerativeAI or ChatGroq).
    """
    provider = get_llm_provider()

    if provider == "Groq":
        api_key = get_groq_api_key()
        if not api_key:
            raise ValueError(
                "GROQ_API_KEY not found. Please add it to your .env file or input it in the UI sidebar.\n"
                "Get a free key at: https://console.groq.com/keys"
            )
        # Using Llama 3.1 70B model via Groq for high-quality, fast RAG answers
        return ChatGroq(
            model="llama-3.1-70b-versatile",
            groq_api_key=api_key,
            temperature=temperature,
            max_tokens=1024,
        )
    else:
        # Default to Gemini
        api_key = get_gemini_api_key()
        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY not found. Please add it to your .env file or input it in the UI sidebar.\n"
                "Get a free key at: https://aistudio.google.com/app/apikey"
            )
        return ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",     # fast, free, 1M context window
            google_api_key=api_key,
            temperature=temperature,       # low = more factual, less creative
            max_output_tokens=1024,        # cap response length (~750 words max)
        )


def ask_question(question: str, paper_id: str, top_k: int = 4) -> dict:
    """
    Ask a question about a paper and get a cited answer.

    This is the main function called by app.py when the user hits "Ask".
    Uses LCEL (LangChain Expression Language) to build a clean pipeline.

    Args:
        question : The user's natural language question.
        paper_id : Which paper to query.
        top_k    : Number of chunks to retrieve for context.

    Returns:
        A dict with:
          - "answer"   : The LLM's answer string
          - "sources"  : List of source dicts with text, metadata, citation
          - "question" : The original question (for display)

    LCEL Chain breakdown:
        retriever          → gets top-k Document objects from ChromaDB
        _format_docs()     → converts List[Document] → single string
        RunnablePassthrough() → passes the question straight through unchanged
        prompt             → formats the template with context + question
        llm                → generates the answer (returns AIMessage object)
        StrOutputParser()  → extracts .content string from AIMessage

    Example:
        result = ask_question("What datasets were used?", "paper.pdf")
        print(result["answer"])
        for src in result["sources"]:
            print(src["citation"])  # "📄 Paper Title · Chunk 7"
    """
    # ── Step 1: Set up components ──────────────────────────────────────────
    retriever = get_retriever(paper_id, top_k=top_k)
    llm       = get_llm(temperature=0.1)
    prompt    = ChatPromptTemplate.from_template(RAG_PROMPT_TEMPLATE)
    parser    = StrOutputParser()

    # ── Step 2: Fetch source documents SEPARATELY for citation display ─────
    # We retrieve docs once here so we can display citations in the UI.
    # The chain also retrieves them internally — but doesn't return them.
    source_docs = retriever.invoke(question)

    # ── Step 3: Build the LCEL chain using the pipe operator ───────────────
    # This is the modern LangChain way. Read left to right:
    #
    # RunnableParallel creates two parallel branches:
    #   "context"  branch: question → retriever → _format_docs → context string
    #   "question" branch: question → pass through unchanged
    # Both branches feed into the prompt template simultaneously.
    #
    # Then: prompt → llm → parser (sequential)
    rag_chain = (
        RunnableParallel(
            context=retriever | _format_docs,   # retrieve docs & format to string
            question=RunnablePassthrough(),      # pass question through unchanged
        )
        | prompt         # inject context + question into the template
        | llm            # Gemini generates the answer (returns AIMessage)
        | parser         # extract the text string from AIMessage
    )

    # ── Step 4: Invoke the chain ───────────────────────────────────────────
    # This triggers all API calls:
    #   1. Gemini Embedding API: embed the question
    #   2. ChromaDB: nearest neighbor search (local, fast)
    #   3. Gemini LLM API: generate the answer
    answer = rag_chain.invoke(question)

    # ── Step 5: Format source citations from retrieved documents ───────────
    sources = []
    seen_chunks = set()  # deduplicate: same chunk shouldn't appear twice

    for doc in source_docs:
        chunk_key = doc.metadata.get("chunk_index", id(doc))

        if chunk_key not in seen_chunks:
            seen_chunks.add(chunk_key)
            sources.append({
                "text": doc.page_content,
                "metadata": doc.metadata,
                "citation": format_source_citation(doc.metadata),
            })

    return {
        "answer": answer,
        "sources": sources,
        "question": question,
    }
