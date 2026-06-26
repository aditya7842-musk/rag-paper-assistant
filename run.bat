@echo off
REM run.bat - Automatically activates the .venv virtual environment and runs the Streamlit app.

if not exist .venv (
    echo [ERROR] Virtual environment (.venv) not found in this directory.
    echo Please create it first by running: python -m venv .venv
    pause
    exit /b 1
)

echo Activating virtual environment (.venv)...
call .venv\Scripts\activate.bat

echo Starting RAG Research Paper Assistant...
streamlit run app.py
