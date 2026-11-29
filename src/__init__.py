"""
Package init: runs before any module in src/ is imported.

torch, faiss and scikit-learn each bundle their own OpenMP thread library.
On macOS, using them multithreaded in one process caused deadlocks and
segmentation faults (e.g. a crash when importing langchain_ollama after the
embedding model had run). Forcing a single OpenMP thread fixes it.
Cost: embedding ~1.7x slower at indexing time. The LLM is unaffected because
it runs in the separate Ollama server process.
This must be set before torch/faiss are imported, which is why it lives here.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
