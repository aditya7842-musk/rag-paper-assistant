# 📄 RAG Research Paper Assistant

> An AI-powered research paper assistant built with **Python · Streamlit · LangChain · Gemini · ChromaDB**

[![Python](https://img.shields.io/badge/Python-3.10+-blue)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35-red)](https://streamlit.io)
[![LangChain](https://img.shields.io/badge/LangChain-0.2-green)](https://langchain.com)

---

## 🧠 What it does

Upload any research paper PDF and:
- **Ask questions** and get cited answers (RAG pipeline)
- **Generate summaries** automatically
- **Compare two papers** side-by-side using AI
- **Semantic search** across all uploaded papers

## 🏗️ Architecture

```
PDF → Text Extraction → Chunking → Embeddings → ChromaDB
                                                    ↓
              User Question → Semantic Search → Gemini LLM → Cited Answer
```

## 🚀 Quick Start

```bash
# 1. Clone the repo
git clone https://github.com/aditya7842-musk/rag-paper-assistant.git
cd rag-paper-assistant

# 2. Create a virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Mac/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add your Gemini API key
cp .env.example .env
# Edit .env and paste your key from https://aistudio.google.com/app/apikey

# 5. Run the app
streamlit run app.py
```

## 🛠️ Tech Stack

| Layer | Tool |
|-------|------|
| UI | Streamlit |
| PDF Parsing | PyMuPDF |
| Text Splitting | LangChain RecursiveCharacterTextSplitter |
| Embeddings | Gemini `embedding-001` |
| Vector Store | ChromaDB (local, persistent) |
| LLM | Gemini `gemini-1.5-flash` |

## 📁 Project Structure

```
rag-paper-assistant/
├── app.py                  # Streamlit UI
├── core/
│   ├── pdf_processor.py    # PDF text extraction
│   ├── chunker.py          # Text chunking
│   ├── embeddings.py       # Gemini embeddings
│   ├── vector_store.py     # ChromaDB operations
│   ├── retriever.py        # Semantic search
│   ├── rag_chain.py        # RAG Q&A chain
│   ├── summarizer.py       # Summarization
│   └── comparator.py       # Paper comparison
├── utils/helpers.py
├── data/uploads/
└── requirements.txt
```

## 📝 License

MIT
