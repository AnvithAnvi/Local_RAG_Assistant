import uuid
import chromadb
import ollama

EMBED_MODEL = "nomic-embed-text"  # must match app/embedder.py

def get_chroma_client(persist_directory: str = "data/chroma"):
    """Initialize or load a persistent ChromaDB client."""
    return chromadb.PersistentClient(path=persist_directory)

def _embed_query(text: str) -> list[float]:
    """Use Ollama embeddings for query to match stored vectors."""
    return ollama.embeddings(model=EMBED_MODEL, prompt=text)["embedding"]

def add_to_chroma(collection, chunks: list[str], embeddings: list[list[float]], doc_id: str):
    """Add text chunks + embeddings to Chroma with doc metadata."""
    ids = [f"{doc_id}-{uuid.uuid4().hex}" for _ in chunks]
    metadatas = [{"doc_id": doc_id} for _ in chunks]
    collection.add(documents=chunks, embeddings=embeddings, ids=ids, metadatas=metadatas)
    print(f"✅ Added {len(chunks)} chunks to ChromaDB for doc_id={doc_id}")

def query_chroma(collection, query_text: str, top_k: int = 5, doc_id: str | None = None):
    """Search similar chunks using the SAME embedding model as storage."""
    query_vec = _embed_query(query_text)
    where = {"doc_id": doc_id} if doc_id else None
    results = collection.query(
        query_embeddings=[query_vec],
        n_results=top_k,
        where=where,
        include=["documents", "metadatas", "distances"]
    )
    docs   = results.get("documents", [[]])[0]
    metas  = results.get("metadatas", [[]])[0]
    dists  = results.get("distances", [[]])[0]
    return [{"text": d, "meta": m, "score": s} for d, m, s in zip(docs, metas, dists)]

def list_doc_ids(collection, limit: int = 10_000) -> list[str]:
    """Return distinct doc_ids currently stored in the collection."""
    # Pull metadatas in bulk and dedupe
    got = collection.get(include=["metadatas"], limit=limit)
    metas = got.get("metadatas", [])
    doc_ids = []
    for m in metas:
        if isinstance(m, dict) and "doc_id" in m:
            doc_ids.append(m["doc_id"])
    # Sometimes metadatas is a list of dicts; sometimes list of lists (older APIs)
    for sub in metas:
        if isinstance(sub, list):
            for m in sub:
                if isinstance(m, dict) and "doc_id" in m:
                    doc_ids.append(m["doc_id"])
    # Deduplicate while preserving order
    seen, unique = set(), []
    for d in doc_ids:
        if d not in seen:
            seen.add(d)
            unique.append(d)
    return unique
