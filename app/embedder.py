import ollama

def get_embedding(text: str) -> list[float]:
    """
    Generate an embedding vector for a given text using Ollama’s local embedding model.
    You must have an embedding model installed (for example: 'nomic-embed-text' or 'all-minilm').
    """
    try:
        # Change model name if you prefer another embedding model
        response = ollama.embeddings(model="nomic-embed-text", prompt=text)
        return response["embedding"]
    except Exception as e:
        print(f"❌ Embedding generation failed: {e}")
        return []
