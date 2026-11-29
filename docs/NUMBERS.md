# Numbers I could be asked about

Every concrete value in the project, kept up to date phase by phase.
"TBD (Phase N)" means the value is measured in that phase.

## Environment (Phase 0)

| Item | Value |
|---|---|
| Machine | MacBook Air, Intel Core i3-1000NG4 (2 cores / 4 threads, 1.1 GHz), no GPU used |
| RAM | 8 GB |
| OS | macOS 15.7 (x86_64) |
| Python | 3.12.14 (venv created with `uv`) |
| Ollama | 0.40.19 |
| Key packages | langchain-core 1.8.5, langchain-community 0.4.2, langchain-ollama 1.2.0, langchain-huggingface 1.3.0, langchain-text-splitters 1.2.0, faiss-cpu 1.16.0, sentence-transformers 5.7.0, torch 2.2.2, streamlit 1.67.0 |

## LLM

| Item | Value |
|---|---|
| LLM (default) | `llama3.2:3b`: 3.2 B parameters, Q4_K_M 4-bit quantization, 2.0 GB on disk |
| LLM (fallback) | `llama3.2:1b`: 1.2 B parameters, Q8_0 8-bit quantization, 1.3 GB on disk |
| Context window (model max) | 131,072 tokens |
| Temperature | 0.1 |
| Final choice | TBD (Phase 4, after comparing answer quality and latency on real questions) |

### Phase 0 speed benchmark (CPU only, 631-token RAG-style prompt, 57–59 generated tokens, temperature 0.1)

| Model | Prompt processing | Generation | Cold load | Total (warm) |
|---|---|---|---|---|
| llama3.2:1b | 39.2 tok/s | 9.6 tok/s | ~10 s | 22.3 s |
| llama3.2:3b | 14.9 tok/s | 4.9 tok/s | 16.1 s | ~54 s (70.3 s incl. load) |

Projected per-answer latency for real RAG (≈1,200 prompt tokens with top-4 × 1000-char chunks, ≈150 answer tokens):
3b ≈ 80 s + 31 s ≈ **110 s**; 1b ≈ 31 s + 16 s ≈ **47 s**. Measured values: TBD (Phase 4).

## Embeddings

| Item | Value |
|---|---|
| Model | `sentence-transformers/all-MiniLM-L6-v2` (runs locally on CPU) |
| Vector dimension | 384 |
| Model load time (first run, includes download) | 35.3 s |
| Embedding speed (smoke test) | 100 short sentences in 0.23 s |

## Documents and chunking

| Item | Value |
|---|---|
| PDFs / pages | TBD (Phase 1) |
| Chunk size / overlap | 1000 / 200 characters (starting point) |
| Number of chunks | TBD (Phase 2) |

## Vector store and retrieval

| Item | Value |
|---|---|
| FAISS index type | TBD (Phase 3) |
| Distance metric | TBD (Phase 3) |
| Indexing time | TBD (Phase 3) |
| top-k | 4 |

## Evaluation

TBD (Phase 6)
