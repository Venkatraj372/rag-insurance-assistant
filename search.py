"""Four ways to search 27,413 insurance answers, plus a hybrid:

  BM25       keyword search, written from scratch (the classic search-engine ranking function)
  TF-IDF     keyword vectors + cosine similarity
  LSA        "dense" vectors without a neural net: TF-IDF compressed with SVD
  Dense      neural sentence embeddings (sentence-transformers) + cosine similarity
  Hybrid     Reciprocal Rank Fusion of BM25 and a dense model
"""
import math
from pathlib import Path
import re
import time

import numpy as np
from scipy import sparse

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = set("""a an and are as at be but by can do does for from has have how i if in is it its
me my of on or so that the their them there they this to was what when where which who why will with
you your""".split())


def tokenize(text, remove_stopwords=True):
    toks = TOKEN_RE.findall(text.lower())
    return [t for t in toks if t not in STOPWORDS] if remove_stopwords else toks


# ------------------------------------------------------------------ BM25 from scratch
class BM25:
    """Okapi BM25.  score(q, d) = sum over query terms t of
         idf(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * len(d) / avg_len))
    - idf: rare words count more ("pitbull" > "insurance")
    - k1: term-frequency saturation (the 10th "policy" adds little)
    - b:  length normalisation (long answers don't win just by being long)
    The whole corpus becomes one sparse matrix, so scoring every document is a single sparse product."""

    def __init__(self, k1=1.2, b=0.75):
        self.k1, self.b = k1, b

    def fit(self, docs):
        tokenized = [tokenize(d) for d in docs]
        self.vocab = {}
        rows, cols, vals = [], [], []
        for i, toks in enumerate(tokenized):
            counts = {}
            for t in toks:
                counts[t] = counts.get(t, 0) + 1
            for t, c in counts.items():
                j = self.vocab.setdefault(t, len(self.vocab))
                rows.append(i), cols.append(j), vals.append(c)
        n_docs = len(docs)
        tf = sparse.csr_matrix((vals, (rows, cols)), shape=(n_docs, len(self.vocab)), dtype=np.float32)
        doc_len = np.array([len(t) for t in tokenized], dtype=np.float32)
        df = np.bincount(tf.indices, minlength=len(self.vocab))
        self.idf = np.log(1 + (n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
        norm = self.k1 * (1 - self.b + self.b * doc_len / doc_len.mean())
        tf = tf.tocoo()
        weighted = tf.data * (self.k1 + 1) / (tf.data + norm[tf.row]) * self.idf[tf.col]
        self.matrix = sparse.csr_matrix((weighted, (tf.row, tf.col)), shape=tf.shape).T.tocsr()  # terms x docs
        self.n_docs = n_docs
        return self

    def scores(self, query):
        ids = [self.vocab[t] for t in set(tokenize(query)) if t in self.vocab]
        if not ids:
            return np.zeros(self.n_docs, dtype=np.float32)
        return np.asarray(self.matrix[ids].sum(axis=0)).ravel()

    def search(self, queries, k=100):
        return [top_k(self.scores(q), k) for q in queries]


# ------------------------------------------------------------------ TF-IDF and LSA
class TfidfSearch:
    def __init__(self, lsa_dims=None, min_df=2):
        self.lsa_dims, self.min_df = lsa_dims, min_df

    def fit(self, docs):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(sublinear_tf=True, stop_words=sorted(STOPWORDS), min_df=self.min_df,
                                   token_pattern=r"[A-Za-z0-9]+")
        X = self.vec.fit_transform(docs)
        if self.lsa_dims:
            from sklearn.decomposition import TruncatedSVD
            self.svd = TruncatedSVD(self.lsa_dims, random_state=0)
            self.doc_vecs = l2_normalize(self.svd.fit_transform(X).astype(np.float32))
        else:
            self.doc_vecs = X   # rows already L2-normalised by TfidfVectorizer
        return self

    def encode_queries(self, queries):
        Q = self.vec.transform(queries)
        return l2_normalize(self.svd.transform(Q).astype(np.float32)) if self.lsa_dims else Q

    def search(self, queries, k=100, batch=500):
        out = []
        for s in range(0, len(queries), batch):
            Q = self.encode_queries(queries[s:s + batch])
            S = Q @ self.doc_vecs.T
            S = S.toarray() if sparse.issparse(S) else S
            out.extend(top_k(row, k) for row in np.asarray(S))
        return out


# ------------------------------------------------------------------ neural dense retrieval
class DenseSearch:
    """Embed every answer once (offline), embed the query at search time, rank by cosine similarity.
    Brute force: one matrix multiply over all 27k vectors (a vector database does the same thing approximately, at scale)."""

    def __init__(self, model, query_prefix="", doc_prefix="", batch_size=64, cache_dir=None, name=None):
        self.model = model
        self.query_prefix, self.doc_prefix = query_prefix, doc_prefix
        self.batch_size = batch_size
        self.cache = Path(cache_dir) / f"{name}.npy" if cache_dir and name else None

    def _encode(self, texts, prefix):
        return self.model.encode([prefix + t for t in texts], batch_size=self.batch_size,
                                 normalize_embeddings=True, convert_to_numpy=True,
                                 show_progress_bar=len(texts) > 2000).astype(np.float32)

    def fit(self, docs):
        if self.cache and self.cache.exists():
            self.doc_vecs = np.load(self.cache)
            if len(self.doc_vecs) == len(docs):
                return self
        t0 = time.time()
        self.doc_vecs = self._encode(docs, self.doc_prefix)
        self.encode_time = time.time() - t0
        if self.cache:
            self.cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(self.cache, self.doc_vecs)
        return self

    def search(self, queries, k=100, batch=500):
        Q = self._encode(queries, self.query_prefix)
        out = []
        for s in range(0, len(Q), batch):
            S = Q[s:s + batch] @ self.doc_vecs.T
            out.extend(top_k(row, k) for row in S)
        return out


# ------------------------------------------------------------------ hybrid
def rrf(*rankings_per_method, k=100, c=60):
    """Reciprocal Rank Fusion: score(d) = sum over methods of 1 / (c + rank). Uses ranks only, so
    BM25 scores (unbounded) and cosine similarities (-1..1) never need to be put on the same scale."""
    fused = []
    for lists in zip(*rankings_per_method):
        scores = {}
        for ranking in lists:
            for r, d in enumerate(ranking):
                scores[d] = scores.get(d, 0.0) + 1.0 / (c + r + 1)
        fused.append([d for d, _ in sorted(scores.items(), key=lambda x: -x[1])[:k]])
    return fused


# ------------------------------------------------------------------ helpers and metrics
def l2_normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def top_k(scores, k):
    scores = np.asarray(scores).ravel()
    k = min(k, len(scores))
    idx = np.argpartition(-scores, k - 1)[:k]
    return idx[np.argsort(-scores[idx], kind="stable")].tolist()


def evaluate(rankings, gold_sets, ks=(1, 5, 10, 100)):
    """Recall@k (here: did ANY correct answer appear in the top k), MRR@10 and nDCG@10."""
    hits = {k: 0 for k in ks}
    mrr = ndcg = 0.0
    for ranking, gold in zip(rankings, gold_sets):
        gold = set(gold)
        first = next((r for r, d in enumerate(ranking) if d in gold), None)
        for k in ks:
            hits[k] += first is not None and first < k
        if first is not None and first < 10:
            mrr += 1 / (first + 1)
        dcg = sum(1 / math.log2(r + 2) for r, d in enumerate(ranking[:10]) if d in gold)
        idcg = sum(1 / math.log2(r + 2) for r in range(min(len(gold), 10)))
        ndcg += dcg / idcg
    n = len(rankings)
    out = {f"recall@{k}": round(hits[k] / n, 4) for k in ks}
    out["mrr@10"] = round(mrr / n, 4)
    out["ndcg@10"] = round(ndcg / n, 4)
    return out
