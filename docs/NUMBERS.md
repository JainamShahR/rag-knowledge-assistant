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
| PDFs | 4: ICLR 2026 paper `2.pdf`, ML course notes `CS5590SummaryNotes2025 (1).pdf`, `InfoEdge_Data_Scientist_2025.pdf` (MCQs), `aptitude_questions_and_options.pdf` (MCQs) |
| Raw pages → loaded pages | 199 → 174 (25 blank pages under 20 chars skipped) |
| Pages per file (loaded) | 30 / 132 / 6 / 6 |
| Total text | ≈ 343,700 characters, ≈ 64,300 words |
| Avg chars per raw page | 1,727 (max 5,264) |
| PDF loader | `PyPDFLoader` (pypdf 7.2.0) + Unicode NFKC normalization |
| Load time (all 4 PDFs) | ~6.0–6.4 s |
| PyPDF vs PyMuPDF on `2.pdf` | 2.29 s vs 1.31 s (1.8× faster); 112,755 vs 112,711 chars |
| Ligature effect on similarity | cosine 0.685 (with `ﬀ` glyph) vs 0.894 (plain "ff") |
| Min page length | `MIN_PAGE_CHARS = 20` |
| Splitter | `RecursiveCharacterTextSplitter`, separators `["\n\n", "\n", " ", ""]`, `add_start_index=True` |
| Chunk size / overlap | 1000 / 200 characters (baseline; final choice in Phase 6) |
| Number of chunks (1000/200) | 487 (2.pdf 149, notes 312, InfoEdge 11, aptitude 15) |
| Avg chunk (1000/200) | 812 chars ≈ 219 tokens (max 491 tokens) |
| Characters per token | 3.6–4.1 depending on file |
| Embedding input limit | 256 tokens (`max_seq_length`); longer text silently truncated |
| Chunks over 256 tokens | 500/100: 0% · 1000/200: 29% (141) · 1500/300: 66% (227) |
| Chunk counts by setting | 500/100: 931 · 1000/200: 487 · 1500/300: 345 |
| Split time | 0.03–0.06 s for 174 pages |
| Truncation proof | cosine(text, text + unrelated sentence) = 1.0000 for 491-token chunk vs 0.6000 for 93-token chunk |

## Vector store and retrieval

| Item | Value |
|---|---|
| FAISS index type | TBD (Phase 3) |
| Distance metric | TBD (Phase 3) |
| Indexing time | TBD (Phase 3) |
| top-k | 4 |

## Evaluation

TBD (Phase 6)
