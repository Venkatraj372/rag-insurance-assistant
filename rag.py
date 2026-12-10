"""Retrieval-Augmented Generation over 27,413 insurance answers.

    question ──► retriever (BM25 or embeddings) ──► top-k passages ──► prompt with numbered sources
             ──► LLM writes an answer citing [1], [2] ... ──► answer + which sources it used
"""
from dataclasses import dataclass, field
from pathlib import Path
import re

from search import BM25, DenseSearch

ROOT = Path(__file__).parent
FINETUNED = ROOT / "models" / "minilm-insuranceqa"          # copy from your Day 14 folder
PRETRAINED = "sentence-transformers/all-MiniLM-L6-v2"
REFUSAL = "I don't know based on the provided sources."

STRICT_SYSTEM = f"""You are an insurance help assistant.
Answer the question using ONLY the numbered sources provided.
- After each claim, cite the source number in square brackets, like [1] or [2][3].
- Do not use outside knowledge. If the sources do not contain the answer, reply exactly: "{REFUSAL}"
- Be concise: at most 4 sentences."""

LOOSE_SYSTEM = """You are a helpful insurance assistant. Use the sources below to help answer the question.
Cite sources like [1] where you use them. Be concise: at most 4 sentences."""

CLOSED_BOOK_SYSTEM = """You are a helpful insurance assistant. Answer the question concisely in at most 4 sentences."""


def truncate_words(text, n):
    words = text.split()
    return text if len(words) <= n else " ".join(words[:n]) + " ..."


def tidy(text):
    """InsuranceQA text is tokenised ('do n't', 'policy .'): undo the worst of it for the LLM."""
    text = re.sub(r" ([.,!?;:%)])", r"\1", text)
    text = re.sub(r"\( ", "(", text)
    return text.replace(" n't", "n't").replace(" 's", "'s").replace(" 're", "'re").replace(" 've", "'ve")


def build_prompt(question, passages, max_words=150):
    if not passages:
        return f"Question: {question}\nAnswer:"
    blocks = "\n".join(f"[{i}] {truncate_words(tidy(p), max_words)}" for i, p in enumerate(passages, 1))
    return f"Sources:\n{blocks}\n\nQuestion: {question}\nAnswer:"


def cited_numbers(answer, n_sources):
    """Source numbers cited in the answer, e.g. 'x [1][3] y [2]' -> [1, 3, 2] (in order, unique, valid only)."""
    seen = []
    for group in re.findall(r"\[([\d,\s]+)\]", answer):
        for num in re.findall(r"\d+", group):
            k = int(num)
            if 1 <= k <= n_sources and k not in seen:
                seen.append(k)
    return seen


class Retriever:
    def __init__(self, answers, kind="dense", model_path=None, cache_dir=ROOT / "cache"):
        self.answers, self.kind = answers, kind
        if kind == "bm25":
            self.index = BM25().fit(answers)
            self.name = "BM25"
        elif kind == "dense":
            from sentence_transformers import SentenceTransformer
            path = model_path or (str(FINETUNED) if FINETUNED.exists() else PRETRAINED)
            model = SentenceTransformer(path)
            model.max_seq_length = 256
            self.name = "fine-tuned MiniLM" if "insuranceqa" in str(path) else Path(path).name
            cache = re.sub(r"[^A-Za-z0-9]+", "_", self.name)
            self.index = DenseSearch(model, cache_dir=cache_dir, name=cache).fit(answers)
        else:
            raise ValueError(kind)

    def search(self, questions, k):
        return [r[:k] for r in self.index.search(questions, k=max(k, 10))]


@dataclass
class RAGAnswer:
    question: str
    answer: str
    passage_ids: list
    cited_ids: list = field(default_factory=list)
    refused: bool = False
    meta: dict = field(default_factory=dict)


def is_refusal(answer):
    a = answer.lower()
    return any(p in a for p in ("i don't know", "i do not know", "don't contain", "do not contain",
                                "does not contain", "doesn't contain", "no information", "not mentioned",
                                "cannot find", "can't find", "not provided in the sources",
                                "sources do not", "sources don't"))


def answer_question(llm, question, passages_ids, answers, mode="strict"):
    passages = [answers[i] for i in passages_ids]
    system = {"strict": STRICT_SYSTEM, "loose": LOOSE_SYSTEM, "closed_book": CLOSED_BOOK_SYSTEM}[mode]
    if mode == "closed_book":
        passages, passages_ids = [], []
    text, meta = llm.chat(system, build_prompt(question, passages))
    cites = cited_numbers(text, len(passages))
    return RAGAnswer(question, text, list(passages_ids), [passages_ids[c - 1] for c in cites],
                     is_refusal(text), meta)
