# RAG Knowledge Assistant

Ask questions about your own PDF documents and get answers that are grounded in
those documents, with the file name, page and passage shown for every answer.
Everything runs locally: no API keys, no data leaves the machine.

**Stack:** Python · LangChain · FAISS · Ollama (local LLM) · Streamlit

## Problem

Answers to everyday questions are buried in long PDFs: papers, course notes, policies,
manuals. A general-purpose LLM doesn't know their content and may invent an answer.
This assistant retrieves the relevant passages first and lets a local LLM answer **only**
from them, citing file and page, or saying *"I couldn't find this in the documents."*
For confidential data (banking, pharma, internal policies) it runs fully offline.

## How it works

RAG (Retrieval-Augmented Generation) has two phases.

**1. Indexing phase (offline, once per document set)**
PDFs are loaded page by page, split into overlapping chunks, each chunk is turned
into a 384-number vector (an *embedding*) that captures its meaning, and all
vectors are stored in a FAISS index saved on disk.

**2. Query phase (online, every question)**
The question is embedded with the *same* model, FAISS finds the top-k chunks whose
vectors are closest to the question vector, and those chunks are pasted into a
prompt. The local LLM is told to answer *only* from that context and to cite
file and page, or to say it could not find the answer.

```mermaid
flowchart LR
    subgraph IDX["Indexing phase (offline)"]
        direction LR
        A[PDF files] -->|PyPDFLoader| B[Pages<br/>+ metadata: file, page]
        B -->|RecursiveCharacterTextSplitter<br/>500 chars, 100 overlap| C[Chunks]
        C -->|all-MiniLM-L6-v2| D[384-dim vectors]
        D --> E[(FAISS index<br/>saved to disk)]
    end

    subgraph QRY["Query phase (online)"]
        direction LR
        Q[User question] -->|same embedding model| QV[Question vector]
        QV -->|similarity search, top-k = 4| E
        E --> R[Top-k chunks<br/>+ file, page, score]
        R --> P[Prompt:<br/>rules + context + question]
        P -->|Ollama llama3.2, temp 0.1| L[Answer with citations<br/>or 'I couldn't find this']
    end

    L --> UI[Streamlit UI:<br/>chat + expandable sources]
```

## Project structure

```
app.py              Streamlit UI
src/config.py       all settings in one place
src/loader.py       PDF loading
src/chunker.py      text splitting
src/vectorstore.py  embeddings + FAISS build, save, load, search
src/rag.py          prompt + retrieval + generation
scripts/            one-off experiments (compare_loaders.py, compare_indexes.py)
tests/              headless UI tests (Streamlit AppTest)
eval/               test set and evaluation script
data/               sample PDFs
docs/NUMBERS.md     every measured value (sizes, settings, timings, results)
.streamlit/         server config (localhost only)
```

## Setup

Requirements: Python 3.11–3.12, [Ollama](https://ollama.com) running locally.

```bash
brew install ollama && brew services start ollama
ollama pull llama3.2:3b

uv venv --python 3.12 .venv        # or: python3.12 -m venv .venv
source .venv/bin/activate
uv pip install -r requirements.txt  # or: pip install -r requirements.txt
```

Note for Intel Macs: PyTorch stopped publishing Intel-Mac wheels after 2.2.2, so
`requirements.txt` pins `torch==2.2.2`, `numpy==1.26.4`, `transformers<5` and `pyarrow==25.0.1`.
Install with `--only-binary :all:` so nothing is compiled from source.

## Key design choices

| Component | Choice | Why |
|---|---|---|
| PDF loading | `PyPDFLoader`, one Document per page, NFKC normalisation, skip pages < 20 chars | Page-level citations; ligatures like "ﬀ" became `[UNK]` tokens and cut similarity from 0.89 to 0.69 |
| Chunking | `RecursiveCharacterTextSplitter`, 500 chars / 100 overlap → 931 chunks | Chosen by evaluation over 1000/200: same hit@4, better hit@1, 28% faster; no chunk exceeds the embedder's 256-token limit |
| Embeddings | `all-MiniLM-L6-v2`, 384-dim, normalised | Small, fast on CPU, local |
| Index | FAISS `IndexFlatIP` = exact cosine search | 0.02 ms/query at this size; approximate indexes (IVF, HNSW) only lose recall here |
| Retrieval | top-k = 4 | Enough evidence while keeping CPU prompt-reading time low |
| LLM | `llama3.2:3b` (Ollama), temperature 0.1, 4,096-token context | More faithful than 1b in side-by-side tests |
| Guardrails | Strict prompt + refusal enforced in code; sources always shown | A 3B model doesn't reliably follow "say exactly this" |
| UI | Streamlit, streaming answers, per-session private index | Users never see each other's documents |

## Run

```bash
source .venv/bin/activate
streamlit run app.py          # opens http://localhost:8501
```

1. **Sidebar:** upload PDFs (optionally tick "include sample PDFs from data/"), choose chunk
   size, top-k and Ollama model, then click **Build index**. Each browser session gets its own
   private index: users never see each other's documents, and a page refresh clears it.
2. **Main area:** ask questions in the chat. Each answer streams in token by token and shows
   expandable **Sources** (file, page, similarity, passage) and the response time.

Command-line demos for each step: `python -m src.loader`, `python -m src.chunker`,
`python -m src.vectorstore` (builds the index), `python -m src.rag` (5 test questions).
UI tests (headless, Streamlit AppTest): `python -m tests.test_app`.

## Results

Evaluated on 18 questions over 4 PDFs (174 pages): 15 answerable + 3 unanswerable,
top-k 4, llama3.2:3b on a laptop CPU. Details: `eval/results.md`, `docs/NUMBERS.md`.

| chunk size | hit@1 | hit@4 | correct (manual) | unanswerable refused | false refusals | avg latency |
|---|---|---|---|---|---|---|
| 1000/200 | 53% | 80% | 11/15 | 3/3 | 0 | 55.5 s |
| **500/100 (default)** | **60%** | 80% | **12/15** | **3/3** | **0** | **39.8 s** |

Run it: `python -m eval.evaluate --chunk-sizes 1000 500` (≈65 min on CPU) or add
`--retrieval-only` for retrieval metrics in ≈3 min.


## Limitations

- **Latency**: ≈ 40 s per answer on a 2-core laptop CPU (the LLM reads the prompt at ~15 tokens/s); 1–3 s on a GPU.
- **Exact names and codes** (e.g. framework or dataset names) are often missed by semantic search alone.
- **Tables, figures and scanned PDFs**: text extraction flattens tables; no OCR for image-only pages.
- **Small-model faithfulness**: the 3B model occasionally answers from memory or invents details when retrieval misses.
- **Whole-document questions** ("summarise this PDF") only see the top-4 chunks.
- **No conversational retrieval**: follow-up questions aren't rewritten using chat history.
- **Session-only indexes** in the app: refreshing the page clears them; Streamlit isn't built for many concurrent users.
- **Small evaluation set** (18 questions; one question = 6.7 percentage points).

## Future work

1. Hybrid search: BM25 + FAISS with reciprocal rank fusion (`EnsembleRetriever`).
2. Re-ranking: retrieve 20, keep the best 4 with `cross-encoder/ms-marco-MiniLM-L-6-v2`.
3. Grounding check: verify every answer sentence against the retrieved context.
4. Layout-aware parsing for tables, OCR for scanned pages, token-based chunking.
5. Agentic RAG with LangGraph: routing, relevance grading, query rewriting, tool use.
6. Production: authentication, persistent per-user indexes in a vector database with access control,
   GPU serving, a larger test set with RAGAS metrics in CI.
