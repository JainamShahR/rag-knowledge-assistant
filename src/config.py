"""
All project settings in one place.

Why one file? Every tunable number (chunk size, top-k, model name, ...) lives
here, so an experiment means changing one line instead of hunting through code.
Other modules import from here: `from src.config import CHUNK_SIZE`.
"""

from pathlib import Path

# ---------- Paths ----------
# Project root = the folder that contains src/
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"            # input PDFs
INDEX_DIR = ROOT_DIR / "faiss_index"    # saved FAISS index (created in Phase 3)

# ---------- Loading (Phase 1) ----------
# Pages with fewer characters than this are skipped: blank pages that only
# carry a printed page number ("16"), or scanned pages with no text layer.
MIN_PAGE_CHARS = 20

# ---------- Chunking (Phase 2) ----------
# Measured in characters, not tokens. ~1000 chars is roughly 200-250 tokens.
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# ---------- Embeddings (Phase 3) ----------
# Small, fast sentence-transformer that runs on CPU; outputs 384-dim vectors.
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# ---------- Retrieval (Phase 4) ----------
TOP_K = 4  # how many chunks we pass to the LLM

# ---------- LLM (Phase 4) ----------
OLLAMA_BASE_URL = "http://localhost:11434"
LLM_MODEL = "llama3.2:3b"   # chosen in Phase 0 benchmark (see docs/NUMBERS.md)
LLM_TEMPERATURE = 0.1       # low = more deterministic, less "creative"
