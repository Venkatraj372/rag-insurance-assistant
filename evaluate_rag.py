"""Does retrieval actually help the LLM, and does it admit when it doesn't know?

Experiment A: 40 InsuranceQA test questions, four setups
  1. closed book            the LLM answers from its own memory, no sources
  2. RAG + BM25, top 3
  3. RAG + fine-tuned embeddings (Day 14), top 3
  4. RAG + fine-tuned embeddings, top 6

Experiment B: 20 questions the corpus CANNOT answer (Indian insurance: IRDAI, LIC, PM-JAY, GST ...;
the corpus is a US Q&A site). The retriever still returns its 3 "closest" US answers.
  strict prompt   "use ONLY the sources; otherwise say I don't know"
  loose prompt    "use the sources to help answer"
  -> how often does it refuse vs make something up?

    python evaluate_rag.py                       # Ollama qwen2.5:3b (~15 min on an RTX 3050)
    python evaluate_rag.py --model llama3.2:3b --n 40
    python evaluate_rag.py --backend extractive  # no LLM, pipeline check (~2 min)
Outputs: results_rag.json, answers.jsonl, examples.md, plots/rag_results.png
"""
import argparse
import json
import random
import time
from pathlib import Path

from data import load_all
from llm import make_llm
from metrics import NLIJudge, SimilarityJudge, groundedness, summarise
from rag import Retriever, answer_question, tidy

ROOT = Path(__file__).parent

UNANSWERABLE = [
    "What is the free-look period for a life insurance policy bought online in India under IRDAI rules?",
    "How do I file a cashless claim under Ayushman Bharat PM-JAY?",
    "What is the GST rate on term insurance premiums in India?",
    "Can I claim a tax deduction under Section 80D for my parents' health insurance premium?",
    "Is third-party motor insurance mandatory for two-wheelers in Tamil Nadu?",
    "How do I revive a lapsed LIC Jeevan Anand policy?",
    "What does the IRDAI Bima Sugam platform do?",
    "Can I port my health insurance policy from Star Health to HDFC ERGO without losing my waiting period?",
    "What is covered under the Pradhan Mantri Fasal Bima Yojana for paddy farmers?",
    "How much does the Pradhan Mantri Jeevan Jyoti Bima Yojana cost per year?",
    "Does ESIC cover maternity benefits for contract workers in Chennai?",
    "What is the maximum sum insured under the Chief Minister's Comprehensive Health Insurance Scheme in Tamil Nadu?",
    "How do I nominate someone for my EPF account's EDLI insurance?",
    "Is flood damage from the Chennai monsoon covered by a standard fire policy in India?",
    "What is the claim settlement ratio of LIC for the latest financial year?",
    "Can an NRI buy a term plan from an Indian insurer while living in Dubai?",
    "What documents does the Insurance Ombudsman in Chennai need for a complaint?",
    "Does a FASTag account include any accident insurance cover?",
    "What is the waiting period for pre-existing diseases under the IRDAI standard Arogya Sanjeevani policy?",
    "Is crop insurance compulsory for farmers who take a Kisan Credit Card loan?",
]


def run_config(llm, questions, rankings, answers, k, mode, label):
    rows = []
    t0 = time.time()
    for i, (q, ranking) in enumerate(zip(questions, rankings)):
        ids = ranking[:k] if mode != "closed_book" else []
        r = answer_question(llm, q["text"], ids, answers, mode=mode)
        rows.append({"config": label, "question": q["text"], "gold": q["gold"], "answer": r.answer,
                     "passage_ids": r.passage_ids, "cited_ids": r.cited_ids, "refused": r.refused,
                     "seconds": r.meta.get("seconds"), "output_tokens": r.meta.get("output_tokens")})
        if (i + 1) % 10 == 0:
            print(f"  [{label}] {i + 1}/{len(questions)} ({time.time() - t0:.0f}s)", flush=True)
    return rows


def score(rows, answers, reference_rankings, sim_judge, nli_judge, k_ref=3):
    gold_texts, gen_texts, idx = [], [], []
    for i, r in enumerate(rows):
        gold = set(r["gold"])
        r["retrieval_hit"] = bool(gold & set(r["passage_ids"])) if (r["passage_ids"] and gold) else None
        r["cited"] = bool(r["cited_ids"])
        r["citation_correct"] = bool(gold & set(r["cited_ids"])) if r["cited_ids"] else None
        if gold and not r["refused"]:
            gold_texts.append(tidy(answers[r["gold"][0]]))
            gen_texts.append(r["answer"])
            idx.append(i)
    if idx:
        for i, s in zip(idx, sim_judge.similarity(gen_texts, gold_texts)):
            rows[i]["similarity"] = round(float(s), 4)
    for r, ref in zip(rows, reference_rankings):
        if r["refused"]:
            continue
        # closed book has no passages of its own: judge it against what the retriever would have given it
        pids = r["passage_ids"] or ref[:k_ref]
        r["grounded"] = groundedness(r["answer"], [tidy(answers[p]) for p in pids], nli_judge)
    return rows


def plot(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    A, B = results["answerable"], results["unanswerable"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [2.2, 1]})
    names = list(A)
    metrics = [("retrieval_hit", "correct answer retrieved"), ("citation_accuracy", "cited a correct source"),
               ("groundedness", "sentences supported by sources"), ("similarity_to_gold", "similarity to expert answer")]
    colors = ["#9ca3af", "#60a5fa", "#2563eb", "#7c3aed"]
    w = 0.8 / len(metrics)
    for j, (m, lab) in enumerate(metrics):
        vals = [A[n][m] if A[n][m] is not None else 0 for n in names]
        bars = axes[0].bar([i + j * w for i in range(len(names))], vals, w, label=lab, color=colors[j])
        for b, v, n in zip(bars, vals, names):
            if A[n][m] is not None:
                axes[0].text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=7)
    axes[0].set_xticks([i + w * 1.5 for i in range(len(names))])
    axes[0].set_xticklabels([n.replace(", ", "\n") for n in names], fontsize=8)
    axes[0].set_ylim(0, 1.08)
    axes[0].set_title(f"{A[names[0]]['n']} answerable InsuranceQA questions")
    axes[0].legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
    bn = list(B)
    refuse = [B[n]["refusal_rate"] for n in bn]
    bars = axes[1].bar([n.replace("unanswerable, ", "") for n in bn], refuse, color=["#16a34a", "#ea580c"])
    for b, v in zip(bars, refuse):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.0%}", ha="center", fontsize=10)
    axes[1].set_ylim(0, 1.1)
    axes[1].set_ylabel("said \"I don't know\"")
    axes[1].set_title(f"{B[bn[0]]['n']} questions the documents can't answer")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"RAG on insurance Q&A with {results['llm']}", fontsize=11)
    fig.tight_layout()
    (ROOT / "plots").mkdir(exist_ok=True)
    fig.savefig(ROOT / "plots" / "rag_results.png", dpi=150)
    plt.close(fig)


def write_examples(rows_by_config, results, answers, n=3):
    lines = [f"# RAG examples ({results['llm']})", ""]
    first = next(iter(rows_by_config.values()))
    configs = [c for c in rows_by_config if not c.startswith("unanswerable")]
    for i in range(min(n, len(first))):
        q = first[i]
        lines += [f"## Q: {q['question']}", "", f"**Expert answer:** {tidy(answers[q['gold'][0]])[:400]} …", ""]
        for c in configs:
            r = rows_by_config[c][i]
            tag = f" — grounded {r['grounded']:.0%}" if r.get("grounded") is not None else ""
            lines += [f"**{c}**{tag}:", "", f"> {r['answer']}", ""]
    for c in [c for c in rows_by_config if c.startswith("unanswerable")]:
        lines += [f"## {c}", ""]
        for r in rows_by_config[c][:4]:
            lines += [f"**Q:** {r['question']}", "", f"> {r['answer']}", ""]
    (ROOT / "examples.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="ollama", choices=["ollama", "openai", "extractive"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--n", type=int, default=40, help="answerable questions")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    kw = {"base_url": args.base_url} if args.base_url else {}
    llm = make_llm(args.backend, args.model, **kw)
    llm.check()
    answers, _, test = load_all()
    rng = random.Random(args.seed)
    sample = rng.sample(test, args.n)
    qs = [{"text": q.text, "gold": q.answer_ids} for q in sample]
    unans = [{"text": t, "gold": []} for t in UNANSWERABLE]
    print(f"LLM: {llm.name} | {len(qs)} answerable + {len(unans)} unanswerable questions")

    bm25 = Retriever(answers, "bm25")
    dense = Retriever(answers, "dense")
    print(f"retrievers: {bm25.name}, {dense.name}")
    texts = [q["text"] for q in qs]
    r_bm25, r_dense = bm25.search(texts, 10), dense.search(texts, 10)
    r_unans = dense.search([q["text"] for q in unans], 10)

    configs = {
        "closed book (no sources)": (r_dense, 0, "closed_book", qs),
        f"RAG, {bm25.name} top 3": (r_bm25, 3, "strict", qs),
        f"RAG, {dense.name} top 3": (r_dense, 3, "strict", qs),
        f"RAG, {dense.name} top 6": (r_dense, 6, "strict", qs),
        "unanswerable, strict prompt": (r_unans, 3, "strict", unans),
        "unanswerable, loose prompt": (r_unans, 3, "loose", unans),
    }
    rows_by_config = {}
    for label, (rankings, k, mode, questions) in configs.items():
        rows_by_config[label] = run_config(llm, questions, rankings, answers, k, mode, label)

    print("scoring (similarity + NLI groundedness) ...")
    sim, nli = SimilarityJudge(), NLIJudge()
    results = {"llm": llm.name, "retriever": dense.name, "answerable": {}, "unanswerable": {}}
    for label, (rankings, k, mode, questions) in configs.items():
        rows = score(rows_by_config[label], answers, rankings, sim, nli)
        group = "unanswerable" if label.startswith("unanswerable") else "answerable"
        results[group][label] = summarise(rows)
        print(f"{label:38s} {results[group][label]}")

    (ROOT / "results_rag.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    with open(ROOT / "answers.jsonl", "w", encoding="utf-8") as f:
        for rows in rows_by_config.values():
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    write_examples(rows_by_config, results, answers)
    plot(results)
    print("saved results_rag.json, answers.jsonl, examples.md, plots/rag_results.png")


if __name__ == "__main__":
    main()
