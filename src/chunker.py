"""
Text splitting (Phase 2).

Cuts page-level Documents into smaller, overlapping chunks. Each chunk is
still a Document and keeps its parent's metadata (file name, page), so every
chunk can be cited. We also record `start_index`: where in the page the chunk
begins, which helps locate the exact passage.
"""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import CHUNK_OVERLAP, CHUNK_SIZE


def split_documents(
    documents: list[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Document]:
    """Split Documents into chunks of at most `chunk_size` characters."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,        # max characters per chunk
        chunk_overlap=chunk_overlap,  # characters shared by neighbouring chunks
        # Try to split on paragraphs first, then lines, then words, then characters.
        separators=["\n\n", "\n", " ", ""],
        add_start_index=True,         # adds metadata["start_index"]
    )
    # split_documents copies each page's metadata onto all of its chunks.
    return splitter.split_documents(documents)


if __name__ == "__main__":
    # Demo: python -m src.chunker
    # Compares three chunk settings on all PDFs in data/.
    import statistics
    import time

    from transformers import AutoTokenizer

    from src.config import EMBEDDING_MODEL
    from src.loader import load_pdfs

    pages = load_pdfs()
    # The embedding model's own tokenizer, to check chunks against its 256-token limit.
    tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL)
    MAX_TOKENS = 256

    print(f"{len(pages)} pages in\n")
    print(f"{'size/overlap':>13s} {'chunks':>7s} {'avg chars':>10s} {'avg tokens':>11s} "
          f"{'max tokens':>11s} {'> 256 tok':>10s} {'time':>7s}")

    results = {}
    for size, overlap in [(500, 100), (1000, 200), (1500, 300)]:
        start = time.perf_counter()
        chunks = split_documents(pages, size, overlap)
        elapsed = time.perf_counter() - start

        n_tokens = [len(tokenizer.tokenize(c.page_content)) for c in chunks]
        too_long = sum(n > MAX_TOKENS for n in n_tokens)
        results[size] = chunks
        print(f"{size:>6d}/{overlap:<6d} {len(chunks):7d} "
              f"{statistics.mean(len(c.page_content) for c in chunks):10.0f} "
              f"{statistics.mean(n_tokens):11.0f} {max(n_tokens):11d} "
              f"{too_long:5d} ({too_long / len(chunks):4.0%}) {elapsed:6.2f}s")

    # Every chunk must still know where it came from.
    for size, chunks in results.items():
        assert all("source" in c.metadata and "page" in c.metadata for c in chunks)
    print("\nMetadata check: every chunk has 'source' and 'page' -> OK")
