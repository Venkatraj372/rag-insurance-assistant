"""InsuranceQA V2: real customer questions from insurancelibrary.com, answered by insurance professionals.

Task here: given a question, find its correct answer among ALL 27,413 answers (full-corpus retrieval,
harder than the original 100-candidate setup). Files are downloaded on first use from
github.com/shuzi/insuranceQA (research use only; cite Feng et al., ASRU 2015).
"""
from dataclasses import dataclass
import gzip
from pathlib import Path
import urllib.request

BASE = "https://raw.githubusercontent.com/shuzi/insuranceQA/master/V2/"
FILES = {
    "vocab": "vocabulary",
    "answers": "InsuranceQA.label2answer.token.encoded.gz",
    "train": "InsuranceQA.question.anslabel.token.100.pool.solr.train.encoded.gz",
    "test": "InsuranceQA.question.anslabel.token.100.pool.solr.test.encoded.gz",
}
DATA = Path(__file__).parent / "data"


@dataclass
class Question:
    domain: str
    text: str
    answer_ids: list   # indices into the answers list (one or more correct answers)


def _path(key):
    p = DATA / FILES[key]
    if not p.exists():
        DATA.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {FILES[key]} ...")
        urllib.request.urlretrieve(BASE + FILES[key], p)
    return p


def _lines(p):
    opener = gzip.open if str(p).endswith(".gz") else open
    with opener(p, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line:
                yield line


def load_vocab():
    vocab = {}
    for line in _lines(_path("vocab")):
        idx, word = line.split("\t", 1)
        vocab[idx] = word
    return vocab


_FIXES = {"-LRB-": "(", "-RRB-": ")", "-LSB-": "[", "-RSB-": "]", "``": '"', "\'\'": '"'}


def _decode(tokens, vocab):
    words = [vocab.get(t, t) for t in tokens.split()]
    return " ".join(_FIXES.get(w, w) for w in words)


def load_answers(vocab=None):
    """Returns (answers, label_to_index). answers[i] is the text of answer i."""
    vocab = vocab or load_vocab()
    labels, texts = [], []
    for line in _lines(_path("answers")):
        label, toks = line.split("\t", 1)
        labels.append(label)
        texts.append(_decode(toks, vocab))
    return texts, {lab: i for i, lab in enumerate(labels)}


def load_questions(split, label_to_index, vocab=None, limit=None):
    vocab = vocab or load_vocab()
    out = []
    for line in _lines(_path(split)):
        parts = line.split("\t")
        domain, q, gold = parts[0], parts[1], parts[2]
        ids = [label_to_index[g] for g in gold.split() if g in label_to_index]
        if ids:
            out.append(Question(domain, _decode(q, vocab), ids))
        if limit and len(out) >= limit:
            break
    return out


def load_all(limit_test=None):
    vocab = load_vocab()
    answers, l2i = load_answers(vocab)
    train = load_questions("train", l2i, vocab)
    test = load_questions("test", l2i, vocab, limit=limit_test)
    return answers, train, test
