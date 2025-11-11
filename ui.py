import streamlit as st
import requests

st.set_page_config(page_title="📚 Local RAG Chat", page_icon="🤖", layout="centered")

# Change if your API runs elsewhere
API_URL = "http://127.0.0.1:8000"

def api_up() -> bool:
    try:
        r = requests.get(f"{API_URL}/", timeout=2)
        return r.status_code == 200
    except requests.exceptions.RequestException:
        return False

st.title("📚 Chat with your PDFs — Local RAG Assistant 🤖")
st.caption("All processing happens locally — no cloud, no telemetry 🚀")

# Health check
if api_up():
    st.success("✅ Backend connected")
else:
    st.error("❌ Cannot connect to backend at http://127.0.0.1:8000")
    st.info("Start it with:\n\n`uvicorn app.main:app --reload`")
    st.stop()

# Helpers
def fetch_docs() -> list[str]:
    try:
        r = requests.get(f"{API_URL}/documents", timeout=5)
        if r.ok:
            return r.json().get("documents", [])
    except requests.exceptions.RequestException:
        pass
    return []

st.subheader("📤 Upload a PDF")
uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])
if uploaded_file and st.button("Upload & Index"):
    with st.spinner("Uploading and processing..."):
        try:
            files = {"file": (uploaded_file.name, uploaded_file, "application/pdf")}
            r = requests.post(f"{API_URL}/upload/", files=files, timeout=300)
            if r.ok:
                data = r.json()
                st.success(f"✅ {uploaded_file.name} processed. Chunks added: {data.get('chunks_added')}")
            else:
                st.error(f"Upload failed: {r.status_code}")
                st.code(r.text)
        except requests.exceptions.RequestException as e:
            st.error("Connection problem during upload.")
            st.exception(e)

st.divider()
st.subheader("💬 Ask questions")

docs = fetch_docs()
doc_choice = st.selectbox("Restrict to a specific document (optional)", options=["(All)"] + docs)
query = st.text_input("Your question")

col1, col2, col3 = st.columns(3)
with col1:
    top_k = st.number_input("Top-K passages", min_value=1, max_value=10, value=5, step=1)
with col2:
    preview_btn = st.button("🔎 Preview Top Passages")
with col3:
    ask_btn = st.button("🧠 Ask")

def selected_doc_param():
    return None if (doc_choice in (None, "", "(All)")) else doc_choice

if preview_btn:
    if not query.strip():
        st.warning("Please enter a query to preview passages.")
    else:
        params = {"query": query, "top_k": int(top_k)}
        doc_param = selected_doc_param()
        if doc_param:
            params["doc_id"] = doc_param
        with st.spinner("Retrieving passages..."):
            try:
                r = requests.get(f"{API_URL}/search", params=params, timeout=60)
                if r.ok:
                    matches = r.json().get("matches", [])
                    if not matches:
                        st.warning("No passages found. Try a more specific query or lower Top-K.")
                    else:
                        st.markdown("### 📎 Retrieved Passages")
                        for i, m in enumerate(matches, 1):
                            st.write(f"**{i}. score={m.get('score')} meta={m.get('meta')}**")
                            st.write(m.get("text", "")[:1000] + ("..." if len(m.get("text",""))>1000 else ""))
                else:
                    st.error(f"Preview failed: {r.status_code}")
                    st.code(r.text)
            except requests.exceptions.RequestException as e:
                st.error("Connection problem during preview.")
                st.exception(e)

if ask_btn:
    if not query.strip():
        st.warning("Please enter a question.")
    else:
        params = {"query": query, "top_k": int(top_k)}
        doc_param = selected_doc_param()
        if doc_param:
            params["doc_id"] = doc_param
        with st.spinner("Thinking... 🧠"):
            try:
                r = requests.get(f"{API_URL}/ask/", params=params, timeout=300)
                if r.ok:
                    payload = r.json()
                    st.markdown("### 🧠 Answer")
                    st.info(payload.get("answer", "No answer returned."))
                    sources = payload.get("sources", [])
                    if sources:
                        st.markdown("### 📎 Top sources")
                        for i, s in enumerate(sources, 1):
                            st.write(f"**{i}.** {s[:500]}{'...' if len(s)>500 else ''}")
                else:
                    st.error(f"Query failed: {r.status_code}")
                    st.code(r.text)
            except requests.exceptions.RequestException as e:
                st.error("Connection problem during query.")
                st.exception(e)

st.caption("Made with ❤️ using FastAPI, ChromaDB & Ollama — fully offline.")
