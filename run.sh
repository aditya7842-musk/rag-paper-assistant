#!/bin/bash
# run.sh - Automatically activates the .venv virtual environment and runs the Streamlit app.

if [ ! -d ".venv" ]; then
    echo "[ERROR] Virtual environment (.venv) not found in this directory."
    echo "Please create it first by running: python -m venv .venv"
    exit 1
fi

echo "Activating virtual environment (.venv)..."
source .venv/bin/activate

echo "Starting RAG Research Paper Assistant..."
streamlit run app.py
