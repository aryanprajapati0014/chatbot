# Local RAG Chatbot for Windows

A small Streamlit app that retrieves relevant excerpts from your local TXT,
Markdown, PDF, and DOCX files, then asks a local Ollama model to answer from
those excerpts. Uploaded files and the embedding index are stored in `data\`.

## Requirements

- Windows 10 or 11
- Python 3.10+
- [Ollama for Windows](https://ollama.com/download)

## Setup

Open PowerShell in this folder:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
ollama pull llama3.2
ollama pull nomic-embed-text
python -m streamlit run app.py
```

Ollama must be running while you use the app. Open the local URL printed by
Streamlit, usually `http://localhost:8501`.

If PowerShell prevents virtual environment activation, either allow it for the
current terminal with `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`
or run the environment's Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The sidebar lets you change the Ollama URL and model names. Defaults can also
be set with `OLLAMA_URL`, `OLLAMA_CHAT_MODEL`, and `OLLAMA_EMBED_MODEL`
environment variables.

## Use

1. Choose one or more files in the sidebar and click **Index selected documents**.
2. Ask questions in the chat box. Answers cite retrieved excerpts using `[1]`,
   `[2]`, and so on; expand **Retrieved excerpts** to inspect them.
3. The index persists between runs. To start over, stop the app and remove the
   `data` folder.

Scanned/image-only PDFs need OCR before indexing; this app extracts embedded
PDF text and does not perform OCR.
