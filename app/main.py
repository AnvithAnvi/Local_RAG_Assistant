from typing import Optional
from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import JSONResponse
import os
import shutil
import ollama

from app.ingestion import extract_text_from_pdf, chunk_text
from app.embedder import get_embedding
from app.retriever import (
    get_chroma_client,
    add_to_chroma,
    query_chroma,
    list_doc_ids,
)

APP_TITLE = "Local RAG Pipeline"
UPLOAD_DIR = "data/uploads"
COLLECTION_NAME = "local_docs"

os.makedirs(UPLOAD_DIR, exist_ok=True)

app = FastAPI(title=APP_TITLE)

# Initialize Chroma client & collection
chroma_client = get_chroma_client()
collection = chroma_client.get_or_create_collection(COLLECTION_NAME)

@app.get("/")
def root():
    return {"message": "Local RAG API running 🚀"}

@app.get("/documents")
def list_docs():
    """List distinct doc_ids (filenames) available in the vector store."""
    try:
        docs = list_doc_ids(collection)
        return {"documents": docs}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.post("/upload/")
async def upload_pdf(file: UploadFile = File(...)):
    """Upload a PDF, extract text, embed, and store vectors (tagged with doc_id=filename)."""
    try:
        path = os.path.join(UPLOAD_DIR, file.filename)
        with open(path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        text = extract_text_from_pdf(path)
        chunks = chunk_text(text)
        if not chunks:
            raise ValueError("No extractable text found in the PDF.")

        embeddings = [get_embedding(c) for c in chunks]
        add_to_chroma(collection, chunks, embeddings, doc_id=file.filename)

        return {"message": f"{file.filename} processed successfully", "chunks_added": len(chunks)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/search")
def search_passages(
    query: str,
    doc_id: Optional[str] = Query(default=None, description="Optional: restrict retrieval to this filename"),
    top_k: int = 5,
):
    """Debug endpoint: return top passages directly from retriever (no LLM)."""
    try:
        matches = query_chroma(collection, query, top_k=top_k, doc_id=doc_id)
        return {"matches": matches}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.get("/ask/")
def ask_question(
    query: str,
    doc_id: Optional[str] = Query(default=None, description="Optional: restrict retrieval to this filename"),
    top_k: int = 5
):
    """Query the stored docs and get a grounded LLM answer with sources.
       Falls back to simple extraction if LLM is too conservative.
    """
    try:
        results = query_chroma(collection, query, top_k=top_k, doc_id=doc_id)
        if not results:
            return {"answer": "I don’t know based on the indexed documents.", "sources": []}

        context_blocks = [r["text"] for r in results if r.get("text")]
        context = "\n\n---\n\n".join(context_blocks)

        # 1) Simple heuristic fallback: try to extract a dataset name/URL from context
        import re
        fallback = None
        # common patterns for dataset mentions
        patterns = [
            r"(?:Dataset(?:\s+Name)?[:\-]\s*)(?P<name>.+?)(?:\.|\n|$)",
            r"Kaggle[,:\s]+(?P<name>.+?)\s+URL",
            r"URL[:\s]+https?://(?:www\.)?kaggle\.com/datasets/(?P<owner>[\w\-]+)/(?P<slug>[\w\-]+)"
        ]
        for p in patterns:
            m = re.search(p, context, flags=re.IGNORECASE)
            if m:
                if "owner" in m.groupdict() and "slug" in m.groupdict():
                    fallback = f"Kaggle dataset: {m.group('owner')}/{m.group('slug')}"
                else:
                    fallback = m.group("name").strip(" -–:|")
                break

        # 2) LLM prompt tuned for concise extraction
        prompt = (
            "You are a retrieval QA assistant.\n"
            "Answer concisely using ONLY the Context.\n"
            "If the question asks for a name (e.g., dataset name), return the exact name and, if present, the dataset source (e.g., Kaggle path).\n"
            "If the Context clearly includes a title or URL slug, you MAY infer the dataset name from that.\n"
            "Only say 'I don’t know based on the indexed documents.' when the Context is empty or unrelated.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {query}\n"
            "Answer (one line, no extra commentary):"
        )

        response = ollama.chat(model="llama3", messages=[{"role": "user", "content": prompt}])
        ans = response["message"]["content"].strip()

        # if the model still hedges, use the fallback if we have it
        if "don’t know" in ans.lower() or "don't know" in ans.lower():
            if fallback:
                ans = fallback

        return {"answer": ans, "sources": context_blocks[:3]}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.post("/admin/reset")
def reset_collections():
    """Danger: deletes the whole collection. Re-upload docs after calling this."""
    try:
        chroma_client.delete_collection(COLLECTION_NAME)
        return {"message": "Vector store cleared. Re-upload documents."}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.get("/documents")
def list_docs():
    try:
        docs = list_doc_ids(collection)
        return {"documents": docs}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.get("/stats")
def stats():
    try:
        got = collection.get(include=["metadatas"], limit=1_000_000)
        total = len(got.get("ids", []))
        docs = list_doc_ids(collection)
        return {"total_vectors": total, "documents": docs}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})
