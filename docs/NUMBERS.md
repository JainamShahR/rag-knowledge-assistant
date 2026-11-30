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
| **Final choice** | **`llama3.2:3b`**: 4/5 correct on Phase 4 test vs clearly worse 1b (hallucination + repetition loop); 1.5× slower |
| Context window used (`num_ctx`) | 4,096 tokens |
| Max answer tokens (`num_predict`) | 300 |
| keep_alive | 30 minutes |
| Prompt size (top-4, 1000/200) | 540–1,374 tokens (measured) |

### Phase 4 RAG test (5 questions, top-k 4, temperature 0.1)

| Model | Avg latency | Range | Correct | Hallucinations | "Not found" question |
|---|---|---|---|---|---|
| llama3.2:3b | **66.6 s** | 31.9–110.8 s | 4/5 | 1 (Q4, after retrieval miss, fake citation) | ✔ refused |
| llama3.2:1b | 43.4 s | 13.1–71.0 s | ~2/5 | 1 (Q5, fake citation) + 1 repetition loop | ✗ hallucinated |

- Retrieval share of latency: 26–72 ms (< 0.2%); the LLM is > 99% of the time.
- Q4 retrieval miss: correct chunk ranked 25/487 (score 0.138) due to 5 MCQs in one chunk; the isolated MCQ text scores 0.830.
- Warm-up (cold model load): 3b 13.9 s, 1b 7.7 s.
- `OMP_NUM_THREADS=1` (stability fix): embedding 150 chunks 15.8 s → 27.4 s.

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
| **Chunk size / overlap (final)** | **500 / 100 characters** (chosen in Phase 6; 1000/200 was the baseline) |
| Number of chunks | **931 at 500/100** (final) · 487 at 1000/200 (2.pdf 149, notes 312, InfoEdge 11, aptitude 15) |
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
| Vector store | FAISS (faiss-cpu 1.16.0) via `langchain_community.vectorstores.FAISS` |
| FAISS index type | `IndexFlatIP`: exact (brute-force) inner-product search |
| Distance metric | Cosine similarity (inner product on L2-normalised vectors); higher = more similar |
| Vectors in index | **931 × 384 dims (500/100, final)**; 487 at 1000/200 |
| Index size on disk | 500/100: **1,978 KB** total · 1000/200: `index.faiss` 748 KB (= 487 × 384 × 4 bytes) + `index.pkl` 499 KB = 1,218 KB |
| Indexing time | ≈ 60 s total: load PDFs 6.6 s, split 0.02 s, load model 14–18 s, **embed + build 38–39 s** (~78 ms/chunk), save 0.01 s |
| Index load time | < 0.01 s |
| Retrieval latency | 14–27 ms per question (embedding + search) |
| top-k | 4 |
| Test query scores (top-4) | DataMind: 0.572/0.554/0.553/0.537 ✔ · bias-variance: 0.544/0.507/0.471/0.437 ✔ · attention (not in docs): 0.459/0.439/0.430/0.403 |
| L2 vs cosine | Identical top-4 for 50/50 queries; squared L2 = 2 − 2·cos (0.5942 = 2 − 2×0.7029) |
| Recall@4 vs exact (487 real vectors) | Flat 1.000 · IVF nlist=22 nprobe=1 0.490 · nprobe=8 0.940 · HNSW M=32 0.995 |
| Search speed (19,480 synthetic vectors) | Flat 2.1 ms · IVF nprobe=1 0.025 ms · nprobe=8 0.14 ms · HNSW 0.033 ms (build 1.69 s) |
| Threads | `faiss.omp_set_num_threads(1)` (avoids torch/faiss OpenMP deadlock on macOS) |


## Streamlit app (Phase 5)

| Item | Value |
|---|---|
| UI | Streamlit 1.67.0; chat with history, streaming answers, expandable sources (file, page, similarity, passage), timing line |
| Caching / isolation | Embedding model in `st.cache_resource` (shared, no user data); each user's FAISS index in `st.session_state` (private per session) |
| Build index via UI | 4 sample PDFs → 174 pages → 487 chunks in **102 s** (single-thread embedding) |
| Fresh-question latency via UI (3b) | regularization: 77.5 s total, first token 58.4 s · chi-squared: 178.1 s, first token 84.1 s |
| Time to first token (fresh) | ≈ 45–84 s (prompt reading dominates) |
| Prompt-cache hit (identical question) | first token 0.3–2.2 s; total 12.6 s vs 64.8 s uncached |
| Retrieval inside UI | 66–623 ms (first query includes warm-up) |
| UI tests (AppTest) | 4/4 pass: Ollama down, no index, text-less PDF, normal question + session isolation |
| Refusal guardrail | `clean_answer()` keeps only "I couldn't find this in the documents." when an answer starts with it |
| Extra pin | `pyarrow==25.0.1` (26.x needs NumPy 2; torch 2.2.2 needs NumPy 1.x) |

## Evaluation (Phase 6)

Test set: `eval/test_set.csv`: **18 questions** (15 answerable: 7 paper, 4 course notes,
2 InfoEdge, 2 aptitude; 3 unanswerable). top-k = 4, llama3.2:3b, temperature 0.1.
Judge: llama3.2:3b at temperature 0 (CORRECT / PARTIAL / INCORRECT).

| setting | chunks | hit@1 | hit@4 | judge: correct | manual: correct | false refusals | unanswerable refused | avg latency | avg prompt tokens |
|---|---|---|---|---|---|---|---|---|---|
| 1000/200 | 487 | 53% | 80% | 12/15 | 11/15 | 0/15 | 3/3 | 55.5 s | 1,090 |
| **500/100 (final)** | 931 | **60%** | 80% | 11/15 | **12/15** | 0/15 | **3/3** | **39.8 s** | **701** |

- Accuracy when retrieval hit: 11/12 in both settings → retrieval is the bottleneck.
- Misses in both settings: exact-name questions (LlamaFactory/verl; Kaggle/BIRD/OmniSQL).
- Judge vs manual: 4/5 agreement on the manual sample; 2 judge errors found (1 false positive, 1 false negative).
- Latency range: 22.3–66.5 s (500/100), 19.3–82.5 s (1000/200).
- Full evaluation runtime: ~65 min (2 settings × 18 answers + 30 judge calls). Retrieval-only mode: ~3 min.
- Saved index rebuilt at 500/100: 931 vectors, 1,978 KB, embedding 95.9 s.
