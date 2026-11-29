"""
Prompt + retrieval + generation (Phase 4).

Flow for one question:
  1. retrieve: FAISS returns the top-k chunks with their cosine scores
  2. format:   chunks are pasted into the prompt, each labelled with file and page
  3. generate: the local Ollama LLM answers using only that context, with citations
"""

import time

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from src.config import (
    LLM_KEEP_ALIVE,
    LLM_MAX_TOKENS,
    LLM_MODEL,
    LLM_NUM_CTX,
    LLM_TEMPERATURE,
    NOT_FOUND_MESSAGE,
    OLLAMA_BASE_URL,
    TOP_K,
)
from src.vectorstore import search

# The system message holds the rules; the human message holds context + question.
SYSTEM_PROMPT = f"""You are a question-answering assistant for a set of PDF documents.

Rules:
1. Answer ONLY using the information in the context below. Do not use outside knowledge.
2. If the context does not contain the answer, reply exactly: "{NOT_FOUND_MESSAGE}"
3. After each fact, cite its source in the form (file, page), e.g. (report.pdf, page 3).
4. Be concise: a few sentences or a short list."""

HUMAN_PROMPT = """Context:
{context}

Question: {question}

Answer:"""

PROMPT = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", HUMAN_PROMPT)])


def get_llm(model: str = LLM_MODEL, temperature: float = LLM_TEMPERATURE) -> ChatOllama:
    """Create the Ollama chat model client (the model itself runs in the Ollama server)."""
    return ChatOllama(
        model=model,
        temperature=temperature,
        base_url=OLLAMA_BASE_URL,
        num_ctx=LLM_NUM_CTX,        # context window: must fit rules + 4 chunks + question
        num_predict=LLM_MAX_TOKENS,  # max tokens to generate
        keep_alive=LLM_KEEP_ALIVE,
    )


def format_context(results: list[tuple[Document, float]]) -> str:
    """Turn retrieved chunks into one text block, each labelled with file and page."""
    blocks = []
    for doc, _score in results:
        header = f"[file: {doc.metadata['source']}, page: {doc.metadata['page']}]"
        blocks.append(f"{header}\n{doc.page_content}")
    return "\n\n---\n\n".join(blocks)


def answer_question(question: str, store: FAISS, llm: ChatOllama, k: int = TOP_K) -> dict:
    """Run the full RAG pipeline for one question and time each step."""
    start = time.perf_counter()
    results = search(store, question, k)  # [(Document, cosine score), ...]
    retrieval_time = time.perf_counter() - start

    # LCEL chain: fill the prompt template -> call the LLM
    chain = PROMPT | llm
    start = time.perf_counter()
    message = chain.invoke({"context": format_context(results), "question": question})
    generation_time = time.perf_counter() - start
    usage = message.usage_metadata or {}  # token counts reported by Ollama

    return {
        "question": question,
        "answer": message.content.strip(),
        "prompt_tokens": usage.get("input_tokens", 0),
        "answer_tokens": usage.get("output_tokens", 0),
        "sources": results,
        "retrieval_time": retrieval_time,
        "generation_time": generation_time,
        "total_time": retrieval_time + generation_time,
    }


if __name__ == "__main__":
    # Demo: python -m src.rag [model]   (loads the index built in Phase 3)
    import sys

    from src.vectorstore import get_embeddings, load_index

    model = sys.argv[1] if len(sys.argv) > 1 else LLM_MODEL
    store = load_index(get_embeddings())
    llm = get_llm(model)

    start = time.perf_counter()
    llm.invoke("Reply with OK.")  # warm-up: load the model into RAM so timings are fair
    print(f"Model {model} warm-up: {time.perf_counter() - start:.1f}s\n")

    questions = [
        "What is DataMind and what challenges does it tackle?",
        "What is the bias-variance trade-off?",
        "In the work and wages question, how many days does A alone take and how many days does B alone take?",
        "What is a non-zero vector that changes only by a scalar factor under a linear transformation called?",
        "How does the attention mechanism work in transformers?",  # NOT in the documents
    ]
    for i, q in enumerate(questions, 1):
        r = answer_question(q, store, llm)
        cited = ", ".join(f"{d.metadata['source'][:20]} p{d.metadata['page']} ({s:.2f})" for d, s in r["sources"])
        print(f"Q{i}: {q}")
        print(f"A:  {r['answer']}")
        print(f"    retrieved: {cited}")
        print(f"    tokens: prompt {r['prompt_tokens']}, answer {r['answer_tokens']} | "
              f"time: retrieval {r['retrieval_time'] * 1000:.0f} ms + generation "
              f"{r['generation_time']:.1f}s = {r['total_time']:.1f}s\n")
