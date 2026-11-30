"""
Streamlit UI (Phase 5).   Run: streamlit run app.py

Streamlit re-runs this whole script from top to bottom on every interaction.
- st.session_state is private to each browser session: it holds this user's
  chat history AND this user's FAISS index, so one user's PDFs are never
  visible to another user.
- @st.cache_resource is shared by ALL sessions on the server, so it's only used
  for the embedding model, which contains no user data.
"""

import time

import streamlit as st

from src.chunker import split_documents
from src.config import CHUNK_SIZE, DATA_DIR, LLM_MODEL, TOP_K
from src.loader import load_pdf, load_pdf_bytes
from src.rag import clean_answer, get_llm, list_ollama_models, stream_answer
from src.vectorstore import build_index, get_embeddings, search

st.set_page_config(page_title="RAG Knowledge Assistant", page_icon="📄", layout="wide")


# ---------- Shared resource (safe to share: no user data) ----------
@st.cache_resource(show_spinner="Loading embedding model...")
def cached_embeddings():
    return get_embeddings()


def build_session_index(uploaded_files, include_samples: bool, chunk_size: int) -> None:
    """Build a FAISS index from this user's uploads (+ optional sample PDFs)
    and keep it in this session only."""
    sources = [(f.name, lambda f=f: load_pdf_bytes(f.name, f.getvalue())) for f in uploaded_files]
    if include_samples:
        sources += [(p.name, lambda p=p: load_pdf(p)) for p in sorted(DATA_DIR.glob("*.pdf"))]
    if not sources:
        st.sidebar.error("Upload at least one PDF first.")
        return

    chunk_overlap = chunk_size // 5  # keep overlap at 20% of chunk size
    with st.sidebar.status("Building index...", expanded=True) as status:
        start = time.perf_counter()
        pages, used_files = [], []
        for name, load in sources:
            try:
                file_pages = load()
            except Exception as error:  # corrupt or encrypted PDF
                st.warning(f"Skipped {name}: could not read it ({error}).")
                continue
            if not file_pages:
                st.warning(f"Skipped {name}: no extractable text (scanned or empty PDF?).")
                continue
            pages.extend(file_pages)
            used_files.append(name)
            st.write(f"Loaded {name}: {len(file_pages)} pages")

        if not pages:
            status.update(label="Nothing to index", state="error")
            return

        chunks = split_documents(pages, chunk_size, chunk_overlap)
        st.write(f"Split into {len(chunks)} chunks ({chunk_size}/{chunk_overlap}). Embedding...")
        st.session_state.store = build_index(chunks, cached_embeddings())
        st.session_state.index_info = {"files": used_files, "pages": len(pages),
                                       "chunks": len(chunks), "chunk_size": chunk_size}
        status.update(label=f"Index built: {len(pages)} pages, {len(chunks)} chunks "
                            f"in {time.perf_counter() - start:.0f}s", state="complete", expanded=False)


def show_sources(sources: list[dict]) -> None:
    """Expandable list of the retrieved chunks used for an answer."""
    with st.expander(f"Sources ({len(sources)})"):
        for i, src in enumerate(sources, 1):
            st.markdown(f"**{i}. {src['file']} — page {src['page']}** · similarity {src['score']:.2f}")
            st.caption(src["passage"])


# ---------- Sidebar ----------
st.sidebar.title("📄 Documents")

uploaded = st.sidebar.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
sample_names = [p.name for p in sorted(DATA_DIR.glob("*.pdf"))]
include_samples = st.sidebar.checkbox(
    f"Also include sample PDFs from data/ ({len(sample_names)})", value=False,
    help=", ".join(sample_names) or "No PDFs in data/")

st.sidebar.subheader("Settings")
chunk_size = st.sidebar.select_slider("Chunk size (characters)", options=[500, 1000, 1500], value=CHUNK_SIZE)
top_k = st.sidebar.slider("Top-k chunks", min_value=1, max_value=8, value=TOP_K)

try:
    models = list_ollama_models()
    ollama_ok = True
except ConnectionError:
    models, ollama_ok = [], False
if ollama_ok and models:
    model = st.sidebar.selectbox("Ollama model", models,
                                 index=models.index(LLM_MODEL) if LLM_MODEL in models else 0)
else:
    model = None
    st.sidebar.error("Ollama is not running. Start it with `brew services start ollama` "
                     f"and pull a model: `ollama pull {LLM_MODEL}`.")

if st.sidebar.button("Build index", type="primary", use_container_width=True):
    build_session_index(uploaded or [], include_samples, chunk_size)

info = st.session_state.get("index_info")
if info:
    st.sidebar.caption(f"Your index: {', '.join(info['files'])} · {info['pages']} pages, "
                       f"{info['chunks']} chunks, chunk size {info['chunk_size']}")
    if info["chunk_size"] != chunk_size:
        st.sidebar.info("Chunk size changed: click 'Build index' to apply it.")
st.sidebar.caption("Your documents stay in this browser session only and are not shared "
                   "with other users. Refreshing the page clears them.")

if st.sidebar.button("Clear chat", use_container_width=True):
    st.session_state.messages = []


# ---------- Main area: chat ----------
st.title("RAG Knowledge Assistant")
st.caption("Answers come only from your PDFs, with file and page for every source. "
           "Everything runs locally (FAISS + Ollama).")

if "messages" not in st.session_state:
    st.session_state.messages = []  # each: {"role", "content", "sources", "time"}

# Re-draw the chat history (needed because the script reruns on every interaction)
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            if msg.get("sources"):
                show_sources(msg["sources"])
            if msg.get("time"):
                st.caption(msg["time"])

question = st.chat_input("Ask a question about your documents")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        # Check the two things that must exist before we can answer.
        store = st.session_state.get("store")
        if store is None:
            st.warning("No index yet. Upload PDFs and click **Build index** in the sidebar.")
        elif model is None:
            st.error("Ollama is not running, so no answer can be generated.")
        else:
            start = time.perf_counter()
            results = search(store, question, top_k)
            retrieval_ms = (time.perf_counter() - start) * 1000

            first_token = {}
            status = st.empty()  # waiting message, removed when the first word arrives
            status.info(f"🔎 Found {len(results)} relevant passages. {model} is reading them "
                        f"before answering (about a minute on a laptop CPU)...")

            def timed_stream():
                """Pass tokens through, record when the first one arrived, hide the status."""
                for token in stream_answer(question, results, get_llm(model)):
                    if "t" not in first_token:
                        first_token["t"] = time.perf_counter() - start
                        status.empty()
                    yield token

            placeholder = st.empty()  # lets us replace the streamed text afterwards
            try:
                with placeholder.container():
                    raw_answer = st.write_stream(timed_stream())
                answer = clean_answer(raw_answer)
                if answer != raw_answer.strip():
                    placeholder.markdown(answer)  # e.g. trim text after "not found"
            except Exception as error:  # e.g. Ollama stopped mid-answer
                status.empty()
                answer = f"Error while generating the answer: {error}"
                placeholder.error(answer)

            sources = [{"file": d.metadata["source"], "page": d.metadata["page"],
                        "score": float(s), "passage": d.page_content} for d, s in results]
            timing = (f"⏱ {time.perf_counter() - start:.1f}s total · first token after "
                      f"{first_token.get('t', 0):.1f}s · retrieval {retrieval_ms:.0f} ms · {model} · top-{top_k}")
            show_sources(sources)  # shown even for "not found", so the user sees what was searched
            st.caption(timing)
            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources, "time": timing})
