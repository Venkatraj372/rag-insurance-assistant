"""How do you score a RAG answer when there is no single right wording?

  retrieval hit       the correct expert answer was among the passages given to the LLM
  citation accuracy   the answer cited a passage that is a correct answer
  similarity to gold  embedding cosine between the generated answer and the expert's answer
  groundedness        share of answer sentences that an NLI model says are ENTAILED by the passages
                      (a sentence the passages don't support = possible hallucination)
  refusal rate        how often it said "I don't know" (good on unanswerable questions, bad otherwise)
"""
import re

import numpy as np

NLI_MODEL = "cross-encoder/nli-deberta-v3-xsmall"
SIM_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def strip_citations(text):
    return re.sub(r"\s*\[[\d,\s]+\]", "", text).strip()


def sentences(text):
    text = strip_citations(text)
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", text)
    return [p.strip() for p in parts if len(p.split()) >= 3]


class NLIJudge:
    """Premise = a source passage, hypothesis = one answer sentence. Entailed by any passage = grounded."""

    def __init__(self, model_name=NLI_MODEL, threshold=0.5):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name)
        labels = {i: l.lower() for i, l in self.model.model.config.id2label.items()}
        self.entail_idx = next(i for i, l in labels.items() if "entail" in l)
        self.threshold = threshold

    def entailment(self, pairs):
        if not pairs:
            return np.zeros(0)
        probs = self.model.predict(pairs, apply_softmax=True, batch_size=32, show_progress_bar=False)
        return np.asarray(probs)[:, self.entail_idx]


def groundedness(answer_text, passages, judge, max_premise_words=200):
    """Fraction of sentences entailed (p > threshold) by at least one passage. None if no sentences."""
    sents = sentences(answer_text)
    if not sents or not passages:
        return None
    premises = [" ".join(p.split()[:max_premise_words]) for p in passages]
    pairs = [(p, s) for s in sents for p in premises]
    probs = judge.entailment(pairs).reshape(len(sents), len(premises))
    return float((probs.max(axis=1) > judge.threshold).mean())


class SimilarityJudge:
    def __init__(self, model_name=SIM_MODEL):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)

    def similarity(self, a_texts, b_texts):
        a = self.model.encode([strip_citations(t) for t in a_texts], normalize_embeddings=True, batch_size=64)
        b = self.model.encode(b_texts, normalize_embeddings=True, batch_size=64)
        return (a * b).sum(axis=1)


def summarise(rows):
    """rows: dicts with keys retrieval_hit, cited, citation_correct, refused, similarity, grounded, seconds."""
    n = len(rows)

    def mean(key, subset=None):
        vals = [r[key] for r in (subset if subset is not None else rows) if r.get(key) is not None]
        return round(float(np.mean(vals)), 4) if vals else None

    answered = [r for r in rows if not r["refused"]]
    citing = [r for r in answered if r["cited"]]
    return {
        "n": n,
        "retrieval_hit": mean("retrieval_hit"),
        "refusal_rate": round(sum(r["refused"] for r in rows) / n, 4),
        "cites_a_source": round(len(citing) / max(1, len(answered)), 4) if answered else None,
        "citation_accuracy": mean("citation_correct", citing),
        "similarity_to_gold": mean("similarity", answered),
        "groundedness": mean("grounded", answered),
        "fully_grounded_answers": round(float(np.mean([r["grounded"] == 1.0 for r in answered
                                                 if r.get("grounded") is not None])), 4)
        if any(r.get("grounded") is not None for r in answered) else None,
        "avg_seconds": mean("seconds"),
    }
