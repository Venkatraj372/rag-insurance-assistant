"""Ask the insurance assistant a question.

    python ask.py "my car was hit while parked, will my rates go up?"
    python ask.py "can my parents be beneficiaries of my term policy?" --k 5 --show-sources
    python ask.py "..." --closed-book          # same LLM, no retrieval, for comparison
"""
import argparse

from data import load_answers
from llm import make_llm
from rag import Retriever, answer_question, tidy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="+")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--backend", default="ollama", choices=["ollama", "openai", "extractive"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--retriever", default="dense", choices=["dense", "bm25"])
    ap.add_argument("--closed-book", action="store_true")
    ap.add_argument("--loose", action="store_true", help="don't instruct the model to refuse")
    ap.add_argument("--show-sources", action="store_true")
    args = ap.parse_args()
    q = " ".join(args.question)

    llm = make_llm(args.backend, args.model)
    llm.check()
    answers, _ = load_answers()
    mode = "closed_book" if args.closed_book else ("loose" if args.loose else "strict")
    ids = [] if args.closed_book else Retriever(answers, args.retriever).search([q], args.k)[0]
    r = answer_question(llm, q, ids, answers, mode=mode)

    print(f"\nQ: {q}\n\nA: {r.answer}\n")
    if ids:
        print("Sources" + (" (* = cited)" if r.cited_ids else "") + ":")
        for i, pid in enumerate(ids, 1):
            mark = "*" if pid in r.cited_ids else " "
            text = tidy(answers[pid])
            print(f" {mark}[{i}] {text if args.show_sources else text[:160] + ' ...'}")
    print(f"\n({llm.name}, {r.meta.get('seconds', 0)}s)")


if __name__ == "__main__":
    main()
