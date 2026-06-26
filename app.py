"""
app.py
──────
Phase 1–4: Streamlit Entry Point
  Phase 1 — PDF Upload & Text Extraction
  Phase 2 — Chunking
  Phase 3 — ChromaDB Indexing
  Phase 4 — Semantic Search

Run with:  streamlit run app.py
"""

import streamlit as st
import os
from dotenv import load_dotenv

# ── Load environment variables from .env ──────────────────────────────────
# This must happen BEFORE importing anything that uses GEMINI_API_KEY.
# load_dotenv() reads .env and injects keys into os.environ.
load_dotenv()

# ── Phase 1 imports ───────────────────────────────────────────────────────
from core.pdf_processor import extract_text_from_pdf, save_uploaded_file

# ── Phase 2 imports ───────────────────────────────────────────────────────
from core.chunker import chunk_document_with_metadata, get_chunk_stats

# ── Phase 3 imports ───────────────────────────────────────────────────────
from core.vector_store import index_paper, collection_exists, get_collection_info

# ── Phase 4 imports ───────────────────────────────────────────────────────
from core.retriever import semantic_search

# ── Phase 5 imports ───────────────────────────────────────────────────────
from core.rag_chain import ask_question

# ── Phase 6 imports ───────────────────────────────────────────────────────
from core.summarizer import generate_quick_summary, generate_detailed_summary, generate_eli5_summary

# ── Phase 7 imports ───────────────────────────────────────────────────────
from core.comparator import compare_papers, COMPARISON_DIMENSIONS


# ══════════════════════════════════════════════════════════════════════════
# PAGE CONFIG — must be the FIRST Streamlit call in the script
# ══════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="RAG Paper Assistant",
    page_icon="📄",
    layout="wide",                  # use full browser width
    initial_sidebar_state="expanded",
)


# ══════════════════════════════════════════════════════════════════════════
# CUSTOM CSS — injected once at startup
# ══════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
/* ── Google Font ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* ── Global resets ── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* ── Main background ── */
.stApp {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    color: #e8e8f0;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: rgba(255,255,255,0.05);
    backdrop-filter: blur(12px);
    border-right: 1px solid rgba(255,255,255,0.1);
}

/* ── Cards / containers ── */
.paper-card {
    background: rgba(255,255,255,0.07);
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 14px;
    padding: 20px 24px;
    margin-bottom: 16px;
    backdrop-filter: blur(8px);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.paper-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 32px rgba(108, 99, 255, 0.25);
}

/* ── Section headers ── */
.section-title {
    font-size: 1.1rem;
    font-weight: 600;
    color: #a78bfa;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    margin-bottom: 8px;
}

/* ── Success badge ── */
.badge-success {
    display: inline-block;
    background: rgba(52, 211, 153, 0.15);
    color: #34d399;
    border: 1px solid #34d399;
    border-radius: 20px;
    padding: 2px 12px;
    font-size: 0.8rem;
    font-weight: 500;
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #6c63ff, #a78bfa);
    color: white;
    border: none;
    border-radius: 8px;
    padding: 0.5rem 1.5rem;
    font-weight: 600;
    transition: opacity 0.2s ease, transform 0.15s ease;
}
.stButton > button:hover {
    opacity: 0.88;
    transform: translateY(-1px);
}

/* ── Text area / expander ── */
[data-testid="stExpander"] {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════
# SESSION STATE INITIALISATION
# ══════════════════════════════════════════════════════════════════════════
# st.session_state persists data across Streamlit reruns (every interaction
# triggers a full script rerun, so we must store data in session_state).

if "papers" not in st.session_state:
    # Dict mapping  paper_id (str)  →  paper_data (dict)
    # paper_data keys: text, page_count, file_name, title, pages, chunks, chunk_stats
    st.session_state.papers = {}

if "active_paper_id" not in st.session_state:
    st.session_state.active_paper_id = None

if "indexed_papers" not in st.session_state:
    # Set of paper_ids that have been successfully stored in ChromaDB
    st.session_state.indexed_papers = set()

if "chat_history" not in st.session_state:
    # Dict mapping paper_id → list of {"role": "user"|"assistant", "content": str, "sources": list}
    # Keeps Q&A history per paper across Streamlit reruns
    st.session_state.chat_history = {}

if "summaries" not in st.session_state:
    # Dict mapping  paper_id → {"quick": str, "detailed": str, "eli5": str}
    # Caches generated summaries so we don't re-call the API on every rerun
    st.session_state.summaries = {}

if "comparison_results" not in st.session_state:
    # Dict mapping  "paperId_a::paperId_b" → comparison result dict
    # Caches comparison results between paper pairs
    st.session_state.comparison_results = {}

if "llm_provider" not in st.session_state:
    st.session_state.llm_provider = os.environ.get("LLM_PROVIDER", "Gemini")

if "gemini_api_key" not in st.session_state:
    st.session_state.gemini_api_key = os.environ.get("GEMINI_API_KEY", "")

if "groq_api_key" not in st.session_state:
    st.session_state.groq_api_key = os.environ.get("GROQ_API_KEY", "")


# ══════════════════════════════════════════════════════════════════════════
# SIDEBAR — Upload & Paper List
# ══════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 📄 RAG Paper Assistant")
    st.markdown("*Upload research papers and ask questions*")
    
    # ── API Key & Model Settings ──────────────────────────────────────────
    with st.expander("⚙️ API & Model Settings", expanded=False):
        # 1. LLM Provider selection
        provider = st.selectbox(
            "LLM Provider",
            options=["Gemini", "Groq"],
            index=0 if st.session_state.llm_provider == "Gemini" else 1,
            help="Choose the model provider for text generation. Note that Gemini is always used for vector embeddings."
        )
        st.session_state.llm_provider = provider

        # 2. Gemini Key input
        gemini_key = st.text_input(
            "Gemini API Key",
            value=st.session_state.gemini_api_key,
            type="password",
            placeholder="AIzaSy...",
            help="Get from https://aistudio.google.com/app/apikey"
        )
        st.session_state.gemini_api_key = gemini_key

        # 3. Groq Key input
        groq_key = st.text_input(
            "Groq API Key",
            value=st.session_state.groq_api_key,
            type="password",
            placeholder="gsk_...",
            help="Get from https://console.groq.com/keys"
        )
        st.session_state.groq_api_key = groq_key

        # Validate warning badges
        if provider == "Gemini" and not gemini_key:
            st.warning("⚠️ Gemini Key is required.")
        elif provider == "Groq":
            if not groq_key:
                st.warning("⚠️ Groq Key is required.")
            if not gemini_key:
                st.info("💡 Gemini Key is still needed for embeddings.")

    st.divider()

    # ── File uploader ─────────────────────────────────────────────────────
    # accept_multiple_files=True lets the user upload several PDFs at once.
    uploaded_files = st.file_uploader(
        label="Upload PDF(s)",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload one or more research paper PDFs",
    )

    if uploaded_files:
        if st.button("⚙️ Process Papers", use_container_width=True):
            progress = st.progress(0, text="Starting…")
            for i, uf in enumerate(uploaded_files):
                # Use filename as the unique ID for this paper
                paper_id = uf.name

                # Skip if already processed (avoid re-work on reruns)
                if paper_id not in st.session_state.papers:
                    progress.progress(
                        int((i / len(uploaded_files)) * 50),
                        text=f"📄 Extracting text: {uf.name}",
                    )

                    # 1. Save the in-memory file to disk
                    save_path = save_uploaded_file(uf, save_dir="data/uploads")

                    # 2. Extract text using PyMuPDF
                    paper_data = extract_text_from_pdf(save_path)

                    progress.progress(
                        int((i / len(uploaded_files)) * 50) + 50,
                        text=f"✂️ Chunking: {uf.name}",
                    )

                    # 3. Chunk the text and attach metadata
                    metadata = {
                        "paper_id": paper_id,
                        "title": paper_data["title"],
                        "file_name": paper_data["file_name"],
                    }
                    chunks = chunk_document_with_metadata(
                        paper_data["text"], metadata
                    )
                    paper_data["chunks"] = chunks
                    paper_data["chunk_stats"] = get_chunk_stats(
                        [c["text"] for c in chunks]
                    )

                    # 4. Store everything in session state
                    st.session_state.papers[paper_id] = paper_data

            progress.progress(100, text="✅ Done!")
            st.success(f"✅ {len(uploaded_files)} paper(s) processed & chunked!")

    st.divider()

    # ── Uploaded Papers List ──────────────────────────────────────────────
    if st.session_state.papers:
        st.markdown("### 📚 Loaded Papers")
        for pid, pdata in st.session_state.papers.items():
            is_indexed = pid in st.session_state.indexed_papers or collection_exists(pid)
            status_icon = "🟢" if is_indexed else "🔴"
            label = f"{status_icon} {pdata['title'][:30]}…" if len(pdata['title']) > 30 else f"{status_icon} {pdata['title']}"
            if st.button(label, key=f"select_{pid}", use_container_width=True):
                st.session_state.active_paper_id = pid

        st.divider()
        st.caption("🟢 Indexed in ChromaDB  ·  🔴 Not yet indexed")


# ══════════════════════════════════════════════════════════════════════════
# MAIN AREA
# ══════════════════════════════════════════════════════════════════════════
st.markdown("# 🔬 RAG Research Paper Assistant")
st.markdown("*Powered by Gemini · LangChain · ChromaDB*")
st.divider()

# ── No papers uploaded yet ────────────────────────────────────────────────
if not st.session_state.papers:
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="paper-card">
            <div class="section-title">📤 Step 1</div>
            <h3>Upload PDFs</h3>
            <p>Use the sidebar to upload one or more research paper PDFs.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="paper-card">
            <div class="section-title">🧠 Step 2</div>
            <h3>Process & Index</h3>
            <p>Text is extracted, chunked, and stored as embeddings in ChromaDB.</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="paper-card">
            <div class="section-title">💬 Step 3</div>
            <h3>Ask Questions</h3>
            <p>Ask anything about the paper. Get cited answers powered by Gemini.</p>
        </div>
        """, unsafe_allow_html=True)

# ── Papers loaded — show active paper details ─────────────────────────────
else:
    # Default: show the first paper if none selected
    if st.session_state.active_paper_id is None:
        st.session_state.active_paper_id = list(st.session_state.papers.keys())[0]

    active_id = st.session_state.active_paper_id
    paper = st.session_state.papers[active_id]

    # ── Paper metadata header ─────────────────────────────────────────────
    chunk_stats = paper.get("chunk_stats", {})
    is_indexed = active_id in st.session_state.indexed_papers or collection_exists(active_id)

    # Show index button inline with the header
    hdr_col, btn_col = st.columns([4, 1])
    with hdr_col:
        indexed_badge = (
            "<span class='badge-success'>🟢 Indexed in ChromaDB</span>"
            if is_indexed
            else "<span style='display:inline-block;background:rgba(251,191,36,0.15);color:#fbbf24;border:1px solid #fbbf24;border-radius:20px;padding:2px 12px;font-size:0.8rem;'>🔴 Not Indexed</span>"
        )
        st.markdown(f"""
        <div class="paper-card">
            <div class="section-title">Currently Viewing</div>
            <h2>{paper['title']}</h2>
            <span class="badge-success">✓ Text Extracted</span>&nbsp;
            {indexed_badge}
            <br><br>
            <span style="color: #a0aec0; font-size:0.9rem;">
                📄 {paper['page_count']} pages &nbsp;·&nbsp;
                🔤 {len(paper['text'].split()):,} words &nbsp;·&nbsp;
                ✂️ {chunk_stats.get('count', '—')} chunks
                (avg {chunk_stats.get('avg_length', '—')} chars each)
            </span>
        </div>
        """, unsafe_allow_html=True)

    with btn_col:
        st.markdown("<br>", unsafe_allow_html=True)  # vertical alignment
        if not is_indexed:
            if st.button("🧠 Index in ChromaDB", use_container_width=True, type="primary"):
                if not paper.get("chunks"):
                    st.error("⚠️ Process the paper first (upload → Process Papers).")
                else:
                    with st.spinner("Embedding & storing in ChromaDB…"):
                        index_paper(active_id, paper["chunks"])
                        st.session_state.indexed_papers.add(active_id)
                    st.success("✅ Paper indexed! You can now search it.")
                    st.rerun()
        else:
            col_info = get_collection_info(active_id)
            st.success(f"✅ {col_info['chunk_count']} chunks stored")

    # ── Tabs for different phases ─────────────────────────────────────────
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📄 Text Preview",
        "🔍 Semantic Search",
        "💬 Q&A",
        "📝 Summary",
        "🔀 Compare",
    ])

    with tab1:
        col_text, col_chunks = st.columns([3, 2])

        with col_text:
            st.markdown("### 📃 Extracted Text Preview")
            st.markdown(f"*First 3 pages of **{paper['file_name']}***")
            for i, page_text in enumerate(paper["pages"][:3], start=1):
                with st.expander(f"Page {i}"):
                    st.text(page_text[:2000])
            if paper["page_count"] > 3:
                st.info(f"📌 {paper['page_count'] - 3} more pages extracted and stored in memory")

        with col_chunks:
            st.markdown("### ✂️ Chunk Preview")
            if paper.get("chunks"):
                stats = paper["chunk_stats"]
                st.markdown(f"""
                <div class="paper-card" style="margin-bottom:12px;">
                    <span style="font-size:0.85rem; color:#a0aec0;">
                        <b style="color:#a78bfa;">{stats['count']}</b> chunks &nbsp;·&nbsp;
                        avg <b style="color:#a78bfa;">{stats['avg_length']}</b> chars &nbsp;·&nbsp;
                        min <b style="color:#34d399;">{stats['min_length']}</b> &nbsp;·&nbsp;
                        max <b style="color:#f87171;">{stats['max_length']}</b>
                    </span>
                </div>
                """, unsafe_allow_html=True)

                # Show first 5 chunks as cards
                for chunk_obj in paper["chunks"][:5]:
                    idx   = chunk_obj["metadata"]["chunk_index"]
                    text  = chunk_obj["text"]
                    chars = len(text)
                    with st.expander(f"Chunk {idx}  ({chars} chars)"):
                        st.caption(text[:400] + ("…" if len(text) > 400 else ""))
            else:
                st.info("Process the paper to see chunks here.")

    # ─────────────────────────────────────────────────────────────────────
    # TAB 2 — Semantic Search (Phase 4)
    # ─────────────────────────────────────────────────────────────────────
    with tab2:
        st.markdown("### 🔍 Semantic Search")
        st.markdown("*Find the most relevant passages from this paper*")

        if not is_indexed:
            st.warning("⚠️ Index this paper in ChromaDB first (click the **🧠 Index** button above).")
        else:
            search_query = st.text_input(
                label="Search query",
                placeholder="e.g. How does the attention mechanism work?",
                key="search_query",
            )
            top_k = st.slider("Number of results", min_value=1, max_value=8, value=4, key="top_k")

            if st.button("🔍 Search", key="search_btn", type="primary"):
                if search_query.strip():
                    with st.spinner("Searching…"):
                        results = semantic_search(search_query, active_id, top_k=top_k)

                    if results:
                        st.markdown(f"**Found {len(results)} relevant chunks:**")
                        for i, result in enumerate(results, 1):
                            score_pct  = int(result['score'] * 100)
                            score_color = (
                                "#34d399" if score_pct > 70
                                else "#fbbf24" if score_pct > 40
                                else "#f87171"
                            )
                            with st.expander(
                                f"#{i} · {result['citation']} · "
                                f"Relevance: {score_pct}%"
                            ):
                                # Relevance bar
                                st.markdown(f"""
                                <div style="background:rgba(255,255,255,0.05);border-radius:8px;
                                            padding:2px 8px;margin-bottom:8px;">
                                    <div style="width:{score_pct}%;height:6px;
                                                background:{score_color};border-radius:4px;"></div>
                                </div>
                                """, unsafe_allow_html=True)
                                st.markdown(result["text"])
                    else:
                        st.info("No relevant chunks found. Try a different query.")
                else:
                    st.warning("Please enter a search query.")

    # ─────────────────────────────────────────────────────────────────────
    # TAB 3 — Q&A Chain (Phase 5)
    # ─────────────────────────────────────────────────────────────────────
    with tab3:
        st.markdown("### 💬 Ask Questions About This Paper")
        st.markdown("*Powered by Gemini 1.5 Flash · RAG pipeline · Cited answers*")

        if not is_indexed:
            st.warning("⚠️ Index this paper in ChromaDB first using the **🧠 Index** button above.")
        else:
            # ── Initialize chat history for this paper ──────────────────────────
            if active_id not in st.session_state.chat_history:
                # Start with empty history for this paper
                st.session_state.chat_history[active_id] = []

            history = st.session_state.chat_history[active_id]

            # ── Render existing chat history ─────────────────────────────────
            # st.chat_message() renders chat bubbles (user / assistant)
            for msg in history:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])

                    # Show citations below the assistant's answer
                    if msg["role"] == "assistant" and msg.get("sources"):
                        with st.expander(
                            f"📎 {len(msg['sources'])} source(s) used", expanded=False
                        ):
                            for j, src in enumerate(msg["sources"], 1):
                                st.markdown(f"**Source {j}:** {src['citation']}")
                                st.caption(src["text"][:400] + ("..." if len(src["text"]) > 400 else ""))
                                if j < len(msg["sources"]):
                                    st.divider()

            # ── Question input box ───────────────────────────────────────────
            # st.chat_input() renders a fixed input box at the bottom of the page
            # It returns the submitted text (or None if not submitted)
            user_question = st.chat_input(
                placeholder="Ask anything about this paper…"
            )

            if user_question:
                # 1. Display the user's message immediately
                with st.chat_message("user"):
                    st.markdown(user_question)

                # 2. Add to history right away so UI is responsive
                history.append({
                    "role": "user",
                    "content": user_question,
                    "sources": [],
                })

                # 3. Call the RAG chain (this makes Gemini API calls)
                with st.chat_message("assistant"):
                    with st.spinner("🧠 Thinking…"):
                        try:
                            result = ask_question(
                                question=user_question,
                                paper_id=active_id,
                                top_k=4,
                            )

                            answer  = result["answer"]
                            sources = result["sources"]

                        except Exception as e:
                            answer  = f"❌ Error: {str(e)}"
                            sources = []

                    # 4. Stream-render the answer
                    st.markdown(answer)

                    # 5. Show cited sources in a collapsible expander
                    if sources:
                        with st.expander(
                            f"📎 {len(sources)} source(s) used", expanded=True
                        ):
                            for j, src in enumerate(sources, 1):
                                # Citation badge
                                st.markdown(f"""
                                <div style="background:rgba(108,99,255,0.1);border-left:3px solid #6c63ff;
                                            padding:8px 12px;border-radius:0 8px 8px 0;margin-bottom:8px;">
                                    <span style="color:#a78bfa;font-weight:600;">📎 Source {j}:</span>
                                    <span style="color:#e8e8f0;"> {src['citation']}</span>
                                </div>
                                """, unsafe_allow_html=True)
                                st.caption(src["text"][:500] + ("..." if len(src["text"]) > 500 else ""))
                                if j < len(sources):
                                    st.divider()

                # 6. Save answer + sources to history
                history.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                })

            # ── Clear chat button ───────────────────────────────────────────
            if history:
                if st.button("🗑️ Clear Chat History", key="clear_chat"):
                    st.session_state.chat_history[active_id] = []
                    st.rerun()

    # ─────────────────────────────────────────────────────────────────────
    # TAB 4 — Paper Summary (Phase 6)
    # ─────────────────────────────────────────────────────────────────────
    with tab4:
        st.markdown("### 📝 Paper Summary")
        st.markdown("*Auto-generated summaries using Gemini 1.5 Flash*")

        if not paper.get("chunks"):
            st.warning("⚠️ Process the paper first to generate summaries.")
        else:
            # Initialize the summary cache for this paper
            if active_id not in st.session_state.summaries:
                st.session_state.summaries[active_id] = {}

            paper_summaries = st.session_state.summaries[active_id]

            # ── Summary mode selector ───────────────────────────────────
            mode = st.radio(
                "Summary type:",
                options=["quick", "detailed", "eli5"],
                format_func=lambda x: {
                    "quick":    "⚡ Quick Summary (30 sec read)",
                    "detailed": "📚 Detailed Academic Summary",
                    "eli5":     "👶 ELI5 — Explain Like I'm 5",
                }[x],
                horizontal=True,
                key="summary_mode",
            )

            # ── Generate button ─────────────────────────────────────────
            already_generated = mode in paper_summaries

            btn_label = (
                f"🔄 Regenerate {mode.title()} Summary"
                if already_generated
                else f"✨ Generate {mode.title()} Summary"
            )

            gen_col, dl_col = st.columns([3, 1])
            with gen_col:
                generate_clicked = st.button(
                    btn_label, key=f"gen_summary_{mode}", type="primary"
                )

            # ── Call the summarizer ──────────────────────────────────────
            if generate_clicked:
                spinner_msgs = {
                    "quick":    "⚡ Generating quick summary…",
                    "detailed": "📚 Generating detailed academic summary…",
                    "eli5":     "👶 Simplifying the paper…",
                }
                with st.spinner(spinner_msgs[mode]):
                    try:
                        chunks = paper["chunks"]
                        if mode == "quick":
                            summary = generate_quick_summary(chunks)
                        elif mode == "detailed":
                            summary = generate_detailed_summary(chunks)
                        else:  # eli5
                            summary = generate_eli5_summary(chunks)

                        paper_summaries[mode] = summary

                    except Exception as e:
                        paper_summaries[mode] = f"❌ Error generating summary: {str(e)}"

            # ── Display the summary ──────────────────────────────────────
            if mode in paper_summaries:
                summary_text = paper_summaries[mode]

                # Mode-specific header
                mode_icons = {
                    "quick":    ("⚡", "Quick Summary",   "#6c63ff"),
                    "detailed": ("📚", "Detailed Summary", "#10b981"),
                    "eli5":     ("👶", "Simple Explanation", "#f59e0b"),
                }
                icon, label, color = mode_icons[mode]
                st.markdown(f"""
                <div style="border-left: 3px solid {color}; padding: 4px 16px;
                            margin-bottom: 16px; background: rgba(255,255,255,0.03);
                            border-radius: 0 8px 8px 0;">
                    <span style="color:{color}; font-weight:600;">{icon} {label}</span>
                    <span style="color:#a0aec0; font-size:0.85rem;"> · {paper['title'][:50]}</span>
                </div>
                """, unsafe_allow_html=True)

                # Summary content
                st.markdown(summary_text)

                # Download button — lets user save the summary as a .txt file
                with dl_col:
                    st.markdown("<br>", unsafe_allow_html=True)
                    st.download_button(
                        label="💾 Save",
                        data=summary_text,
                        file_name=f"{active_id.replace('.pdf', '')}_{mode}_summary.txt",
                        mime="text/plain",
                        key=f"dl_{mode}",
                    )
            else:
                # Prompt to generate
                mode_descriptions = {
                    "quick":    "5 key points in under 30 seconds",
                    "detailed": "Full academic breakdown with 7 structured sections",
                    "eli5":     "Plain English explanation with everyday analogies",
                }
                st.markdown(f"""
                <div class="paper-card" style="text-align:center; padding: 40px;">
                    <div style="font-size: 2rem; margin-bottom: 12px;">✨</div>
                    <div style="color: #a78bfa; font-weight:600; margin-bottom:8px;">
                        {mode.upper()} SUMMARY
                    </div>
                    <div style="color: #a0aec0;">{mode_descriptions[mode]}</div>
                    <div style="margin-top:16px; color:#718096; font-size:0.85rem;">
                        Click the Generate button above to create this summary.
                    </div>
                </div>
                """, unsafe_allow_html=True)

    # ─────────────────────────────────────────────────────────────────────
    # TAB 5 — Compare Two Papers (Phase 7)
    # ─────────────────────────────────────────────────────────────────────
    with tab5:
        st.markdown("### 🔀 Compare Two Papers")
        st.markdown("*AI-powered side-by-side analysis across 6 dimensions*")

        all_paper_ids = list(st.session_state.papers.keys())
        indexed_paper_ids = [
            pid for pid in all_paper_ids
            if pid in st.session_state.indexed_papers or collection_exists(pid)
        ]

        if len(indexed_paper_ids) < 2:
            # Not enough indexed papers
            n_indexed = len(indexed_paper_ids)
            n_needed  = 2 - n_indexed
            st.warning(
                f"⚠️ You need at least **2 indexed papers** to compare. "
                f"Currently you have **{n_indexed}** indexed. "
                f"Please index **{n_needed}** more paper(s) using the 🧠 Index button."
            )
            # Show a helpful checklist
            st.markdown("**Steps to compare:**")
            st.markdown("""
            1. Upload 2 or more PDFs using the sidebar
            2. Click **⚙️ Process Papers**
            3. For each paper, click **🧠 Index in ChromaDB**
            4. Come back here to compare
            """)
        else:
            # ── Paper selection dropdowns ──────────────────────────────
            col_a, col_vs, col_b = st.columns([5, 1, 5])

            with col_a:
                paper_a_id = st.selectbox(
                    "📚 Paper A",
                    options=indexed_paper_ids,
                    format_func=lambda pid: st.session_state.papers[pid]["title"][:50],
                    key="compare_paper_a",
                )

            with col_vs:
                st.markdown("<br><br><div style='text-align:center;font-size:1.5rem;color:#a78bfa;'>VS</div>", unsafe_allow_html=True)

            with col_b:
                # Default to second paper, prevent comparing same paper
                other_ids = [pid for pid in indexed_paper_ids if pid != paper_a_id]
                paper_b_id = st.selectbox(
                    "📚 Paper B",
                    options=other_ids,
                    format_func=lambda pid: st.session_state.papers[pid]["title"][:50],
                    key="compare_paper_b",
                )

            title_a = st.session_state.papers[paper_a_id]["title"]
            title_b = st.session_state.papers[paper_b_id]["title"]

            # Cache key: order-insensitive pair
            cache_key = f"{min(paper_a_id, paper_b_id)}::{max(paper_a_id, paper_b_id)}"

            # ── Compare button ─────────────────────────────────────────
            already_compared = cache_key in st.session_state.comparison_results
            btn_label = "🔄 Re-compare Papers" if already_compared else "🔀 Compare Papers"

            if st.button(btn_label, type="primary", key="compare_btn"):
                # Progress bar updates as each dimension is processed
                progress_bar  = st.progress(0, text="Starting comparison…")
                status_text   = st.empty()

                def update_progress(i, total, dim_name):
                    pct = int((i / total) * 90)  # leave 10% for verdict
                    progress_bar.progress(pct, text=f"Comparing: {dim_name}…")
                    status_text.caption(f"Step {i+1}/{total}: {dim_name}")

                try:
                    result = compare_papers(
                        paper_id_a=paper_a_id,
                        paper_id_b=paper_b_id,
                        title_a=title_a,
                        title_b=title_b,
                        progress_callback=update_progress,
                    )
                    progress_bar.progress(100, text="✅ Comparison complete!")
                    status_text.empty()
                    st.session_state.comparison_results[cache_key] = result

                except Exception as e:
                    st.error(f"❌ Comparison failed: {str(e)}")

            # ── Display comparison results ──────────────────────────────
            if cache_key in st.session_state.comparison_results:
                result = st.session_state.comparison_results[cache_key]

                # ── Verdict banner ────────────────────────────────────────
                st.markdown(f"""
                <div style="background: linear-gradient(135deg, rgba(108,99,255,0.15), rgba(167,139,250,0.1));
                            border: 1px solid rgba(108,99,255,0.3); border-radius: 14px;
                            padding: 20px 24px; margin: 16px 0;">
                    <div style="color:#a78bfa; font-weight:700; font-size:1rem;
                                text-transform:uppercase; letter-spacing:0.05em;
                                margin-bottom:10px;">🥇 AI Verdict</div>
                    <div style="color:#e8e8f0;">{result['verdict']}</div>
                </div>
                """, unsafe_allow_html=True)

                # ── Dimension-by-dimension cards ──────────────────────────
                st.markdown("---")
                st.markdown("### 📊 Dimension-by-Dimension Comparison")

                for dim_result in result["dimensions"]:
                    icon = dim_result["icon"]
                    dim_name = dim_result["dimension"]

                    with st.expander(f"{icon} {dim_name}", expanded=True):
                        # Two-column layout: Paper A on left, Paper B on right
                        col_left, col_right = st.columns(2)

                        # Parse the comparison text into sections
                        comp_text = dim_result["comparison"]

                        with col_left:
                            st.markdown(f"""
                            <div style="background:rgba(108,99,255,0.08);
                                        border-radius:10px; padding:12px 16px;
                                        border-top: 3px solid #6c63ff;">
                                <div style="color:#a78bfa; font-weight:600;
                                            font-size:0.85rem; margin-bottom:6px;">
                                    📚 PAPER A
                                </div>
                                <div style="color:#e8e8f0; font-size:0.88rem;">
                                    {title_a[:45]}
                                </div>
                            </div>
                            """, unsafe_allow_html=True)

                        with col_right:
                            st.markdown(f"""
                            <div style="background:rgba(16,185,129,0.08);
                                        border-radius:10px; padding:12px 16px;
                                        border-top: 3px solid #10b981;">
                                <div style="color:#34d399; font-weight:600;
                                            font-size:0.85rem; margin-bottom:6px;">
                                    📚 PAPER B
                                </div>
                                <div style="color:#e8e8f0; font-size:0.88rem;">
                                    {title_b[:45]}
                                </div>
                            </div>
                            """, unsafe_allow_html=True)

                        # Full comparison text below
                        st.markdown(comp_text)

                # ── Download full comparison ───────────────────────────────
                full_report = f"# Paper Comparison Report\n\n"
                full_report += f"**Paper A:** {title_a}\n**Paper B:** {title_b}\n\n"
                full_report += f"## AI Verdict\n{result['verdict']}\n\n"
                for dr in result["dimensions"]:
                    full_report += f"## {dr['icon']} {dr['dimension']}\n{dr['comparison']}\n\n"

                st.download_button(
                    label="💾 Download Full Comparison Report",
                    data=full_report,
                    file_name="paper_comparison_report.md",
                    mime="text/markdown",
                    key="dl_comparison",
                )



