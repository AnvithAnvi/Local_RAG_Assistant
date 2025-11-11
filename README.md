# 🧠 Local RAG Pipeline — Private, Offline AI Assistant

**Description**  
A privacy-first Retrieval-Augmented Generation (RAG) system that lets you **chat with your own PDFs** — completely **offline**.  
It uses **Ollama** for local LLM + embeddings, **ChromaDB** for vector search, **FastAPI** for the backend, and a **Streamlit** UI for an easy chat experience.

Upload documents → chunk → embed → store → retrieve → get grounded answers with cited snippets — all on your machine. 🔐⚡

---

## 🌟 Features

- 📄 **PDF Ingestion**: Extracts and chunks text (with optional OCR fallback for scanned PDFs)  
- 🧭 **Semantic Search**: Fast, local retrieval with **ChromaDB**  
- 🤖 **Local LLM Answers**: Uses **Ollama** (`llama3`) with strict, context-grounded prompts  
- 🧩 **Consistent Embeddings**: **Ollama** embeddings (`nomic-embed-text`) for both indexing & query  
- 🗂️ **Doc Filtering**: Ask questions across all docs or **restrict to a specific file**  
- 🧪 **Debug Tools**: `/search`, `/stats`, and “Preview Top Passages” in the UI  
- 🖥️ **Streamlit UI**: Upload PDFs, preview retrieved passages, and ask questions  
- 🔒 **Privacy-First**: No external APIs required; all data stays local

---

## 🧠 Tech Stack

| Component        | Technology                          |
|------------------|-------------------------------------|
| Backend          | FastAPI                             |
| LLM (Local)      | Ollama (`llama3`)                   |
| Embeddings       | Ollama (`nomic-embed-text`)         |
| Vector DB        | ChromaDB (persistent)               |
| Frontend         | Streamlit                           |
| PDF/Text         | PyPDF2 (optional OCR: pdf2image + pytesseract) |
| Language         | Python 3.10+                        |

---

## 🧾 Project Structure

```
local_rag_pipeline/
│
├── app/
│   ├── __init__.py
│   ├── main.py            # FastAPI API (upload, ask, search, documents, stats)
│   ├── ingestion.py       # PDF → text → chunks (OCR-ready)
│   ├── embedder.py        # Text → embeddings (Ollama)
│   └── retriever.py       # Chroma client, add/query, list docs
│
├── data/
│   ├── uploads/           # Uploaded PDFs (gitignored)
│   └── chroma/            # Vector store persistence (gitignored)
│
├── ui.py                  # Streamlit UI
├── requirements.txt
└── .gitignore
```

---

## 🚀 Quickstart

### 1) Install & prepare
```bash
python -m venv rag_env
source rag_env/bin/activate
pip install -r requirements.txt
```

Pull local models for Ollama (one-time):
```bash
ollama pull llama3
ollama pull nomic-embed-text
```

### 2) Run the backend (FastAPI)
```bash
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
# Open http://127.0.0.1:8000 (Swagger at /docs)
```

### 3) Run the UI (Streamlit)
_In another terminal (same venv):_
```bash
streamlit run ui.py
# Open http://localhost:8501
```

### 4) Use it
1. In the UI, **Upload & Index** a PDF  
2. (Optional) Choose the document in the dropdown  
3. Click **🔎 Preview Top Passages** to see what retrieval finds  
4. Click **🧠 Ask** to get a grounded answer (with top sources)

---

## 🔌 API Endpoints (FastAPI)

- `GET /` — Health check  
- `POST /upload/` — Upload & index a PDF (`multipart/form-data`)  
- `GET /documents` — List filenames currently in the vector store  
- `GET /stats` — Vector count + document summary  
- `GET /search?query=...&doc_id=...&top_k=5` — Preview retrieved passages (no LLM)  
- `GET /ask?query=...&doc_id=...&top_k=5` — Grounded answer (LLM + sources)  
- `POST /admin/reset` — **Danger:** clear the collection

---

## 🧪 Troubleshooting

**UI can’t connect**  
- Ensure backend is running: `python -m uvicorn app.main:app --reload`  
- `API_URL` in `ui.py` must match `http://127.0.0.1:8000`

**“I don’t know based on the indexed documents.”**  
- Click **🔎 Preview Top Passages** — if empty:
  - Re-upload the PDF (index after every reset/restart)
  - Make sure models are pulled: `ollama pull nomic-embed-text && ollama pull llama3`
  - If the PDF is scanned (no text), enable OCR (see below)

**Embedding dimension mismatch**  
- Ensure both indexing & query use **the same embedding model** (`nomic-embed-text`) — already handled in this code

**File upload error about multipart**  
```bash
pip install python-multipart
```

**Reset the store**  
```bash
rm -rf data/chroma && mkdir -p data/chroma
```

---

## 🧾 OCR (for scanned PDFs)

If your PDFs are scanned (images only), enable OCR:

```bash
# macOS
brew install poppler tesseract
pip install pdf2image pytesseract pillow
```

Then use the OCR-enabled `ingestion.py` (already structured to fallback if text is missing).

---

## 🔐 Security & Privacy

- All processing happens **locally**; no document content is sent to external APIs  
- Vector store (**ChromaDB**) persists to `data/chroma/` (gitignored)  
- Uploaded files saved to `data/uploads/` (gitignored)

---

## 🗺️ Roadmap

- 🔁 Chat history & citations UI  
- 🪄 Reranking for higher Top-K quality  
- 🐳 Docker Compose (Ollama + API + UI)  
- 🔎 Web UI search over all docs  
- 🧠 Summarization & “suggest questions” modes

---

## 👨‍💻 Author

**Krishna Anvith Vattikuti**  
📍 New Jersey, NJ  
📧 vattikutianvith@gmail.com

---
