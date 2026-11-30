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
# Measured in characters, not tokens. ~500 chars is roughly 120 tokens (MiniLM limit: 256).
CHUNK_SIZE = 500     # chosen in Phase 6 evaluation (vs 1000/200): same hit@4, 28% faster, no truncation
CHUNK_OVERLAP = 100  # 20% of chunk size

# ---------- Embeddings (Phase 3) ----------
# Small, fast sentence-transformer that runs on CPU; outputs 384-dim vectors.
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# ---------- Retrieval (Phase 4) ----------
TOP_K = 4  # how many chunks we pass to the LLM

# ---------- LLM (Phase 4) ----------
OLLAMA_BASE_URL = "http://localhost:11434"
LLM_MODEL = "llama3.2:3b"   # chosen in Phase 4: more faithful than 1b, 1.5x slower (docs/NUMBERS.md)
LLM_TEMPERATURE = 0.1       # low = more deterministic, less "creative"
LLM_NUM_CTX = 4096          # context window in tokens; prompt must fit or Ollama truncates it
LLM_MAX_TOKENS = 300        # cap on answer length (bounds latency on CPU)
LLM_KEEP_ALIVE = "30m"      # keep the model loaded in RAM between questions

# Exact sentence the LLM must use when the context has no answer
# (also used by the evaluation to detect "not found" answers).
NOT_FOUND_MESSAGE = "I couldn't find this in the documents."
