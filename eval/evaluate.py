"""
Evaluation (Phase 6).

For each chunk setting: build an index from data/, then for every question in
eval/test_set.csv measure
  - retrieval hit@1 and hit@k: did the expected file+page appear in the top results?
  - answer correctness: LLM-as-judge (same Ollama model, temperature 0) compares the
    answer with the expected answer -> CORRECT / PARTIAL / INCORRECT
  - "not found" behaviour: unanswerable questions must get the refusal sentence;
    answerable questions must NOT (a "false refusal")
  - latency of each answer

Run:
  python -m eval.evaluate --chunk-sizes 1000 500                  # full evaluation (slow)
  python -m eval.evaluate --chunk-sizes 1000 500 --retrieval-only # retrieval metrics only (fast)
Outputs: eval/results_<size>.csv (one row per question) and eval/results.md (summary).
"""

import argparse
import time
from pathlib import Path

import pandas as pd
from langchain_core.prompts import ChatPromptTemplate

from src.chunker import split_documents
from src.config import NOT_FOUND_MESSAGE, TOP_K
from src.loader import load_pdfs
from src.rag import answer_question, get_llm
from src.vectorstore import build_index, get_embeddings, search

EVAL_DIR = Path(__file__).resolve().parent

JUDGE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You grade answers from a question-answering system. Compare the candidate "
               "answer with the reference answer and reply with exactly one word:\n"
               "CORRECT - the candidate contains the key facts of the reference and does not contradict it\n"
               "PARTIAL - the candidate contains some key facts but misses others\n"
               "INCORRECT - the candidate is wrong, contradicts the reference, or says it could not find the answer"),
    ("human", "Question: {question}\nReference answer: {reference}\nCandidate answer: {candidate}\n\nGrade:"),
])


def judge(judge_llm, question: str, reference: str, candidate: str) -> str:
    """Ask the judge LLM for a one-word grade."""
    reply = (JUDGE_PROMPT | judge_llm).invoke(
        {"question": question, "reference": reference, "candidate": candidate}).content.upper()
    for grade in ("INCORRECT", "PARTIAL", "CORRECT"):  # check INCORRECT first: it contains "CORRECT"
        if grade in reply:
            return grade
    return "UNPARSED"


def is_hit(results, source: str, pages: set[int]) -> bool:
    """True if any retrieved chunk comes from the expected file and one of the expected pages."""
    return any(d.metadata["source"] == source and d.metadata["page"] in pages for d, _ in results)


def evaluate_setting(pages, embeddings, test_set, chunk_size, llm, judge_llm) -> pd.DataFrame:
    chunks = split_documents(pages, chunk_size, chunk_size // 5)
    start = time.perf_counter()
    store = build_index(chunks, embeddings)
    print(f"\n=== chunk size {chunk_size}/{chunk_size // 5}: {len(chunks)} chunks, "
          f"index built in {time.perf_counter() - start:.0f}s ===", flush=True)

    rows = []
    for q in test_set.itertuples():
        row = {"id": q.id, "question": q.question, "answerable": q.answerable}
        if q.answerable == "yes":
            expected_pages = {int(p) for p in str(q.expected_pages).split(";")}
            results = search(store, q.question, TOP_K)
            row["hit@1"] = is_hit(results[:1], q.expected_source, expected_pages)
            row[f"hit@{TOP_K}"] = is_hit(results, q.expected_source, expected_pages)
            row["top_score"] = round(float(results[0][1]), 3)

        if llm is not None:
            r = answer_question(q.question, store, llm)
            refused = r["answer"] == NOT_FOUND_MESSAGE
            row.update(answer=r["answer"], refused=refused, latency_s=round(r["total_time"], 1),
                       prompt_tokens=r["prompt_tokens"], answer_tokens=r["answer_tokens"])
            if q.answerable == "no":
                row["grade"] = "CORRECT" if refused else "INCORRECT"   # must refuse
            elif refused:
                row["grade"] = "INCORRECT"                               # false refusal
            else:
                row["grade"] = judge(judge_llm, q.question, q.expected_answer, r["answer"])

        rows.append(row)
        print(f"  Q{q.id:>2} hit@{TOP_K}={row.get(f'hit@{TOP_K}', '-')!s:5} "
              f"grade={row.get('grade', '-'):9} {row.get('latency_s', '')}s  {q.question[:60]}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(EVAL_DIR / f"results_{chunk_size}.csv", index=False)
    return df


def summarize(df: pd.DataFrame, chunk_size: int, n_chunks: int) -> dict:
    ans, unans = df[df.answerable == "yes"], df[df.answerable == "no"]
    s = {"setting": f"{chunk_size}/{chunk_size // 5}", "chunks": n_chunks,
         "hit@1": f"{ans['hit@1'].mean():.0%}", f"hit@{TOP_K}": f"{ans[f'hit@{TOP_K}'].mean():.0%}"}
    if "grade" in df:
        s["correct"] = f"{(ans.grade == 'CORRECT').sum()}/{len(ans)}"
        s["partial"] = f"{(ans.grade == 'PARTIAL').sum()}/{len(ans)}"
        s["false refusals"] = f"{ans.refused.sum()}/{len(ans)}"
        s["refused unanswerable"] = f"{unans.refused.sum()}/{len(unans)}"
        s["avg latency"] = f"{df.latency_s.mean():.1f}s"
        s["avg prompt tokens"] = f"{df.prompt_tokens.mean():.0f}"
    return s


def markdown_table(rows: list[dict]) -> str:
    """Tiny markdown table writer (avoids an extra dependency just for one table)."""
    headers = list(rows[0])
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(r.get(h, "")) for h in headers) + " |" for r in rows]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk-sizes", type=int, nargs="+", default=[1000, 500])
    parser.add_argument("--retrieval-only", action="store_true")
    args = parser.parse_args()

    test_set = pd.read_csv(EVAL_DIR / "test_set.csv")
    pages, embeddings = load_pdfs(), get_embeddings()
    llm = judge_llm = None
    if not args.retrieval_only:
        llm, judge_llm = get_llm(), get_llm(temperature=0)
        llm.invoke("Reply with OK.")  # warm-up so the first question's latency is fair

    summaries = []
    for size in args.chunk_sizes:
        df = evaluate_setting(pages, embeddings, test_set, size, llm, judge_llm)
        summaries.append(summarize(df, size, len(split_documents(pages, size, size // 5))))

    table = markdown_table(summaries)
    print("\n" + table)
    mode = "retrieval only" if args.retrieval_only else "full"
    (EVAL_DIR / "results.md").write_text(
        f"# Evaluation results ({mode})\n\n{len(test_set)} questions "
        f"({(test_set.answerable == 'yes').sum()} answerable, {(test_set.answerable == 'no').sum()} unanswerable), "
        f"top-k = {TOP_K}\n\n{table}\n")
