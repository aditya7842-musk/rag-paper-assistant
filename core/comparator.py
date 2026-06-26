"""
core/comparator.py
──────────────────
Phase 7: Compare Two Research Papers Side-by-Side

Concept:
  Researchers often need to understand HOW two papers relate:
    - Do they solve the same problem differently?
    - Does Paper B improve on Paper A's results?
    - What datasets do both use? What's unique to each?

  Naive approach: paste both full papers into one prompt → too slow,
  burns context window, and Gemini can lose track of which paper is which.

  Our approach — "RAG-grounded comparison":
    1. For each comparison dimension (methodology, results, etc.):
       a. Query BOTH papers' ChromaDB collections with the same question
       b. Retrieve top-K chunks from each paper
       c. Feed BOTH sets of chunks to Gemini with a structured prompt
       d. Ask Gemini to compare the two papers on THAT specific dimension
    2. Combine all dimension-answers into a structured comparison report

  Why dimension-by-dimension?
    - Focused retrieval: each dimension has a targeted query
      e.g., "experimental results" → pulls results sections, not intro
    - Better LLM focus: one comparison at a time = less confusion
    - Richer output: each section has its own cited evidence

  Alternative: "holistic comparison" (one big prompt comparing everything)
    - Simpler code, but shallower analysis
    - We offer BOTH modes so you can demo the difference!
"""

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from core.retriever import semantic_search
from utils.helpers import (
    get_llm_provider,
    get_gemini_api_key,
    get_groq_api_key
)


# ── Comparison Dimension Definitions ─────────────────────────────────────
# Each dimension has:
#   name   : display label
#   query  : the search query used to retrieve relevant chunks
#   icon   : emoji for the UI
COMPARISON_DIMENSIONS = [
    {
        "name": "Problem Statement",
        "query": "what problem does this paper solve research gap motivation",
        "icon": "🎯",
    },
    {
        "name": "Methodology & Architecture",
        "query": "methodology architecture approach model design system",
        "icon": "⚙️",
    },
    {
        "name": "Datasets & Experiments",
        "query": "dataset experimental setup benchmark evaluation protocol",
        "icon": "🧪",
    },
    {
        "name": "Results & Performance",
        "query": "results performance accuracy metrics BLEU ROUGE F1 improvement",
        "icon": "📊",
    },
    {
        "name": "Key Contributions",
        "query": "contribution novelty innovation we propose we introduce our approach",
        "icon": "🌟",
    },
    {
        "name": "Limitations",
        "query": "limitation weakness future work constraint drawback",
        "icon": "⚠️",
    },
]


# ── Prompt Templates ──────────────────────────────────────────────────────

DIMENSION_COMPARISON_PROMPT = """You are an expert AI research analyst comparing two research papers.

You have been given relevant passages from TWO different papers on the topic: "{dimension}".

Your task: Compare the two papers specifically on this dimension. Be precise and cite specific details.

Structure your comparison as:
**Paper A ({title_a}):**
[What Paper A says about {dimension} — 2-4 sentences with specific details]

**Paper B ({title_b}):**
[What Paper B says about {dimension} — 2-4 sentences with specific details]

**Key Differences:**
[1-3 bullet points highlighting the most important differences on this dimension]

**Similarity:**
[Any common ground or shared approaches — 1 sentence]

---

PAPER A — "{title_a}" relevant passages:
{context_a}

PAPER B — "{title_b}" relevant passages:
{context_b}

Comparison on "{dimension}":"""


OVERALL_VERDICT_PROMPT = """You are an expert AI research analyst.
You have just completed a detailed comparison of two research papers across multiple dimensions.

Based on the following dimension-by-dimension comparisons, provide:

1. **Overall Verdict** (2-3 sentences): Which paper makes a stronger overall contribution and why?
2. **Best Use Cases**:
   - When would you prefer Paper A?
   - When would you prefer Paper B?
3. **Research Lineage** (1-2 sentences): Are these papers competing, complementary, or does one build on the other?

Paper A: {title_a}
Paper B: {title_b}

Dimension comparisons:
{comparisons_summary}

Overall Analysis:"""


def _get_llm(temperature: float = 0.2):
    """Return the selected LLM (Gemini or Groq) for comparison tasks."""
    provider = get_llm_provider()

    if provider == "Groq":
        api_key = get_groq_api_key()
        if not api_key:
            raise ValueError("GROQ_API_KEY not found. Please add it to your .env file or input it in the UI sidebar.")
        return ChatGroq(
            model="llama-3.1-70b-versatile",
            groq_api_key=api_key,
            temperature=temperature,
            max_tokens=1024,
        )
    else:
        api_key = get_gemini_api_key()
        if not api_key:
            raise ValueError("GEMINI_API_KEY not found. Please add it to your .env file or input it in the UI sidebar.")
        return ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=api_key,
            temperature=temperature,
            max_output_tokens=1024,
        )


def _get_context_for_dimension(
    paper_id: str,
    query: str,
    top_k: int = 3,
) -> str:
    """
    Retrieve and format the most relevant chunks from a paper for a given query.

    Args:
        paper_id : ChromaDB collection to search.
        query    : What to search for (e.g., "experimental results and metrics").
        top_k    : How many chunks to retrieve.

    Returns:
        Formatted string of retrieved passages.
    """
    results = semantic_search(query, paper_id, top_k=top_k)

    if not results:
        return "[No relevant passages found for this dimension]"

    # Join the text of retrieved chunks with separators
    passages = [r["text"] for r in results]
    return "\n\n---\n\n".join(passages)


def compare_on_dimension(
    paper_id_a: str,
    paper_id_b: str,
    title_a: str,
    title_b: str,
    dimension: dict,
) -> dict:
    """
    Compare two papers on a single dimension (e.g., "Methodology").

    This is called once per dimension. It:
      1. Retrieves relevant chunks from BOTH papers using the dimension's query
      2. Feeds both sets of chunks to Gemini with a structured comparison prompt
      3. Returns the comparison text + the source chunks for citations

    Args:
        paper_id_a : Collection name for Paper A.
        paper_id_b : Collection name for Paper B.
        title_a    : Human-readable title of Paper A.
        title_b    : Human-readable title of Paper B.
        dimension  : Dict with "name", "query", "icon" keys.

    Returns:
        Dict with:
          - "dimension" : dimension name
          - "icon"      : emoji
          - "comparison": LLM-generated comparison text
          - "context_a" : retrieved chunks from Paper A (for citations)
          - "context_b" : retrieved chunks from Paper B (for citations)
    """
    dim_name  = dimension["name"]
    dim_query = dimension["query"]

    # Retrieve relevant chunks from both papers in parallel (sequential for simplicity)
    context_a = _get_context_for_dimension(paper_id_a, dim_query, top_k=3)
    context_b = _get_context_for_dimension(paper_id_b, dim_query, top_k=3)

    # Build and invoke the comparison chain
    llm    = _get_llm(temperature=0.2)
    prompt = ChatPromptTemplate.from_template(DIMENSION_COMPARISON_PROMPT)
    parser = StrOutputParser()

    chain = prompt | llm | parser

    comparison = chain.invoke({
        "dimension":  dim_name,
        "title_a":    title_a,
        "title_b":    title_b,
        "context_a":  context_a,
        "context_b":  context_b,
    })

    return {
        "dimension":  dim_name,
        "icon":       dimension["icon"],
        "comparison": comparison,
        "context_a":  context_a,
        "context_b":  context_b,
    }


def compare_papers(
    paper_id_a: str,
    paper_id_b: str,
    title_a: str,
    title_b: str,
    dimensions: list[dict] = None,
    progress_callback=None,
) -> dict:
    """
    Run a full multi-dimension comparison between two papers.

    This is the main function called by app.py.

    Args:
        paper_id_a        : Paper A's ChromaDB collection ID.
        paper_id_b        : Paper B's ChromaDB collection ID.
        title_a           : Paper A display title.
        title_b           : Paper B display title.
        dimensions        : Which dimensions to compare. Defaults to all 6.
        progress_callback : Optional callable(i, total, dim_name) for UI progress bar.

    Returns:
        Dict with:
          - "title_a", "title_b" : paper titles
          - "dimensions"         : list of dimension comparison dicts
          - "verdict"            : overall AI verdict string
    """
    if dimensions is None:
        dimensions = COMPARISON_DIMENSIONS

    dimension_results = []

    for i, dim in enumerate(dimensions):
        # Update the UI progress bar if a callback is provided
        if progress_callback:
            progress_callback(i, len(dimensions), dim["name"])

        result = compare_on_dimension(
            paper_id_a, paper_id_b,
            title_a, title_b,
            dim,
        )
        dimension_results.append(result)

    # ── Generate the overall verdict ──────────────────────────────────────
    # Summarise all dimension comparisons into a brief overall analysis
    comparisons_summary = "\n\n".join([
        f"### {r['dimension']}\n{r['comparison'][:400]}..."
        for r in dimension_results
    ])

    llm    = _get_llm(temperature=0.3)
    prompt = ChatPromptTemplate.from_template(OVERALL_VERDICT_PROMPT)
    parser = StrOutputParser()
    chain  = prompt | llm | parser

    verdict = chain.invoke({
        "title_a":             title_a,
        "title_b":             title_b,
        "comparisons_summary": comparisons_summary,
    })

    return {
        "title_a":    title_a,
        "title_b":    title_b,
        "dimensions": dimension_results,
        "verdict":    verdict,
    }
