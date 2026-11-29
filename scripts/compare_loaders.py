"""
Phase 1 experiment: compare PyPDFLoader (pypdf) with PyMuPDFLoader (PyMuPDF)
on one PDF. Measures speed and shows how the extracted text differs.

Run: python -m scripts.compare_loaders [file name in data/]
"""

import sys
import time

from langchain_community.document_loaders import PyMuPDFLoader, PyPDFLoader

from src.config import DATA_DIR

pdf_path = DATA_DIR / (sys.argv[1] if len(sys.argv) > 1 else "2.pdf")


def timed_load(loader_class):
    """Load the PDF with the given loader class, return (pages, seconds)."""
    start = time.perf_counter()
    pages = loader_class(str(pdf_path)).load()
    return pages, time.perf_counter() - start


pypdf_pages, pypdf_time = timed_load(PyPDFLoader)
mupdf_pages, mupdf_time = timed_load(PyMuPDFLoader)

print(f"File: {pdf_path.name}\n")
print(f"{'':12s} {'pages':>6s} {'chars':>9s} {'words':>8s} {'time':>8s}")
for name, pages, secs in [("PyPDF", pypdf_pages, pypdf_time),
                          ("PyMuPDF", mupdf_pages, mupdf_time)]:
    text = "".join(p.page_content for p in pages)
    print(f"{name:12s} {len(pages):6d} {len(text):9,d} {len(text.split()):8,d} {secs:7.2f}s")
print(f"\nPyMuPDF is {pypdf_time / mupdf_time:.1f}x faster")

# Metadata keys each loader produces
print("\nPyPDF metadata keys:  ", sorted(pypdf_pages[0].metadata))
print("PyMuPDF metadata keys:", sorted(mupdf_pages[0].metadata))

# Show the page where the two extractions differ most in length
diffs = [abs(len(a.page_content) - len(b.page_content)) for a, b in zip(pypdf_pages, mupdf_pages)]
i = diffs.index(max(diffs))
print(f"\nBiggest difference: page {i + 1} "
      f"(PyPDF {len(pypdf_pages[i].page_content):,} vs PyMuPDF {len(mupdf_pages[i].page_content):,} chars)")
for name, pages in [("PyPDF", pypdf_pages), ("PyMuPDF", mupdf_pages)]:
    print(f"\n----- {name}, page {i + 1}, first 500 chars -----")
    print(pages[i].page_content[:500])
