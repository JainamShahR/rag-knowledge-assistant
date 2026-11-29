"""
Embeddings + FAISS: build, save, load, search (Phase 3).

- Embedding model: all-MiniLM-L6-v2 turns text into 384-number vectors.
- Vectors are L2-normalised (length 1), so inner product = cosine similarity.
- FAISS index: IndexFlatIP, exact search (compares the query with every vector).
- Score returned by search(): cosine similarity, higher = more similar (max 1.0).
"""

import json

import faiss
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from src.config import CHUNK_OVERLAP, CHUNK_SIZE, EMBEDDING_MODEL, INDEX_DIR, TOP_K

# torch (embeddings) and faiss each bundle their own OpenMP thread library; using
# both multithreaded in one process can deadlock on macOS. Our index is small,
# so single-threaded FAISS search loses nothing.
faiss.omp_set_num_threads(1)

INFO_FILE = "info.json"  # small file saved next to the index describing how it was built


def get_embeddings() -> HuggingFaceEmbeddings:
    """Load the local sentence-transformers model (downloaded once, then cached)."""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        # Normalise every vector to length 1 -> inner product equals cosine similarity.
        encode_kwargs={"normalize_embeddings": True},
    )


def build_index(chunks: list[Document], embeddings: HuggingFaceEmbeddings) -> FAISS:
    """Embed all chunks and put the vectors in a flat inner-product FAISS index."""
    return FAISS.from_documents(
        chunks,
        embeddings,
        distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,  # -> faiss.IndexFlatIP
    )


def save_index(store: FAISS, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP) -> None:
    """Save the index plus an info.json recording the settings used to build it."""
    store.save_local(str(INDEX_DIR))  # writes index.faiss (vectors) + index.pkl (texts, metadata)
    info = {
        "embedding_model": EMBEDDING_MODEL,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "num_chunks": store.index.ntotal,
        "dimension": store.index.d,
    }
    (INDEX_DIR / INFO_FILE).write_text(json.dumps(info, indent=2))


def load_index(embeddings: HuggingFaceEmbeddings) -> FAISS:
    """Load a saved index from disk. Raises FileNotFoundError if none was built."""
    if not (INDEX_DIR / "index.faiss").exists():
        raise FileNotFoundError(f"No index found in {INDEX_DIR}. Build the index first.")

    # Guard: the query must be embedded with the same model the index was built with,
    # otherwise the vectors live in different "meaning spaces" and search is garbage.
    info = json.loads((INDEX_DIR / INFO_FILE).read_text())
    if info["embedding_model"] != EMBEDDING_MODEL:
        raise ValueError(
            f"Index was built with {info['embedding_model']} but config uses "
            f"{EMBEDDING_MODEL}. Rebuild the index."
        )

    # index.pkl is a Python pickle, and loading a pickle can run code. That's only
    # safe for files we created ourselves, so LangChain makes us opt in explicitly.
    return FAISS.load_local(str(INDEX_DIR), embeddings, allow_dangerous_deserialization=True)


def search(store: FAISS, query: str, k: int = TOP_K) -> list[tuple[Document, float]]:
    """Return the k most similar chunks as (Document, cosine similarity) pairs."""
    return store.similarity_search_with_score(query, k=k)


if __name__ == "__main__":
    # Demo: python -m src.vectorstore
    # Builds the index from data/, saves it, loads it back, runs 3 test questions.
    import time

    from src.chunker import split_documents
    from src.loader import load_pdfs

    def timed(label, fn, *args):
        start = time.perf_counter()
        result = fn(*args)
        print(f"{label:28s} {time.perf_counter() - start:6.2f}s")
        return result

    pages = timed("Load PDFs", load_pdfs)
    chunks = timed("Split into chunks", split_documents, pages)
    embeddings = timed("Load embedding model", get_embeddings)
    store = timed("Embed + build FAISS index", build_index, chunks, embeddings)
    timed("Save index to disk", save_index, store)
    store = timed("Load index from disk", load_index, embeddings)

    size_kb = sum(f.stat().st_size for f in INDEX_DIR.iterdir()) / 1024
    print(f"\nIndex: {type(store.index).__name__}, {store.index.ntotal} vectors x "
          f"{store.index.d} dims, {size_kb:,.0f} KB on disk ({len(pages)} pages)")

    questions = [
        "What is DataMind and what problems does it address?",
        "What is the bias-variance trade-off?",
        "How does the attention mechanism work in sequence models?",
    ]
    for q in questions:
        start = time.perf_counter()
        results = search(store, q)
        ms = (time.perf_counter() - start) * 1000
        print(f"\nQ: {q}   ({ms:.0f} ms incl. embedding the question)")
        for rank, (doc, score) in enumerate(results, 1):
            snippet = " ".join(doc.page_content.split())[:110]
            print(f"  {rank}. score={score:.3f}  {doc.metadata['source'][:28]:28s} "
                  f"p.{doc.metadata['page']:<4d} {snippet}...")
