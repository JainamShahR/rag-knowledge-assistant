"""
PDF loading (Phase 1).

Turns PDF files into LangChain `Document` objects: one Document per page,
each carrying the page text plus metadata saying where it came from.
That metadata (file name + page number) is what makes citations possible later.
"""

import logging
import tempfile
import unicodedata
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

from src.config import DATA_DIR, MIN_PAGE_CHARS

# Slightly malformed PDFs make pypdf log hundreds of harmless warnings
# ("Ignoring wrong pointing object ..."). Only show real errors.
logging.getLogger("pypdf").setLevel(logging.ERROR)


def load_pdf(path: Path) -> list[Document]:
    """Load one PDF and return one Document per non-empty page."""
    path = Path(path)
    pages = PyPDFLoader(str(path)).load()  # uses the `pypdf` library underneath

    documents = []
    for page in pages:
        # Skip pages with (almost) no extractable text: blank pages that only
        # show a page number, or scanned images with no text layer.
        # They would only create useless chunks.
        if len(page.page_content.strip()) < MIN_PAGE_CHARS:
            continue

        # NFKC normalization turns typographic ligatures into plain letters,
        # e.g. "diﬀerence" (one 'ﬀ' glyph) -> "difference". Without it the
        # embedding model's tokenizer sees an unknown token: [UNK].
        page.page_content = unicodedata.normalize("NFKC", page.page_content)

        # Clean up metadata for citations:
        # - PyPDFLoader stores the full path; we only want the file name.
        # - PyPDFLoader counts pages from 0; humans count from 1.
        page.metadata["source"] = path.name
        page.metadata["page"] = page.metadata["page"] + 1
        documents.append(page)

    return documents


def load_pdf_bytes(file_name: str, data: bytes) -> list[Document]:
    """Load a PDF that arrived as bytes (e.g. a Streamlit upload).
    PyPDFLoader needs a file path, so write it to a temporary folder under its
    original name (which becomes the citation), load it, then delete the folder."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / file_name
        path.write_bytes(data)
        return load_pdf(path)  # the Documents keep the text in memory


def load_pdfs(folder: Path = DATA_DIR) -> list[Document]:
    """Load every PDF in a folder (sorted by name, so results are repeatable)."""
    documents = []
    for pdf_path in sorted(Path(folder).glob("*.pdf")):
        documents.extend(load_pdf(pdf_path))
    return documents


if __name__ == "__main__":
    # Demo: python -m src.loader
    import time
    from collections import Counter

    start = time.perf_counter()
    docs = load_pdfs()
    elapsed = time.perf_counter() - start

    print(f"Loaded {len(docs)} pages from {DATA_DIR.name}/ in {elapsed:.2f}s\n")
    for name, n_pages in Counter(d.metadata["source"] for d in docs).items():
        n_chars = sum(len(d.page_content) for d in docs if d.metadata["source"] == name)
        print(f"  {name:45s} {n_pages:3d} pages  {n_chars:7,d} chars")

    sample = docs[0]
    print("\n--- Sample Document ---")
    print("type:    ", type(sample).__name__)
    print("metadata:", sample.metadata)
    print("page_content (first 400 chars):")
    print(sample.page_content[:400])
