"""Character n-gram vectoriser written from scratch.

This is the 'learned representation' input: the model sees only raw characters,
with none of the hand-crafted features from src/features.py. Output is a SciPy
CSR matrix so the network's first layer can use sparse matrix products.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
from scipy import sparse


class CharNgramVectorizer:
    def __init__(self, ngram_range=(2, 4), max_features=3000, lowercase=True,
                 sublinear_tf=True, min_df=3):
        self.ngram_range = ngram_range
        self.max_features = max_features
        self.lowercase = lowercase
        self.sublinear_tf = sublinear_tf
        self.min_df = min_df
        self.vocabulary_ = {}
        self.idf_ = None

    def _grams(self, s: str):
        if self.lowercase:
            s = s.lower()
        s = f"^{s}$"                      # boundary markers
        lo, hi = self.ngram_range
        for n in range(lo, hi + 1):
            for i in range(len(s) - n + 1):
                yield s[i:i + n]

    def fit(self, docs):
        df = Counter()
        for d in docs:
            df.update(set(self._grams(d)))
        items = [(g, c) for g, c in df.items() if c >= self.min_df]
        items.sort(key=lambda kv: (-kv[1], kv[0]))
        items = items[: self.max_features]
        self.vocabulary_ = {g: i for i, (g, _) in enumerate(items)}
        n_docs = len(docs)
        counts = np.array([c for _, c in items], dtype=np.float64)
        self.idf_ = np.log((1.0 + n_docs) / (1.0 + counts)) + 1.0
        return self

    def transform(self, docs):
        vocab = self.vocabulary_
        indptr = [0]
        indices, data = [], []
        for d in docs:
            row = Counter()
            for g in self._grams(d):
                j = vocab.get(g)
                if j is not None:
                    row[j] += 1
            if row:
                indices.extend(row.keys())
                data.extend(row.values())
            indptr.append(len(indices))
        X = sparse.csr_matrix(
            (np.asarray(data, dtype=np.float64),
             np.asarray(indices, dtype=np.int32),
             np.asarray(indptr, dtype=np.int64)),
            shape=(len(docs), len(vocab)),
        )
        if self.sublinear_tf:
            X.data = 1.0 + np.log(X.data)
        X = X.multiply(self.idf_[np.newaxis, :]).tocsr()
        # L2 row normalisation keeps long URLs from dominating
        norms = np.sqrt(X.multiply(X).sum(axis=1)).A.ravel()
        norms[norms == 0] = 1.0
        X = sparse.diags(1.0 / norms) @ X
        return X.tocsr()

    def fit_transform(self, docs):
        return self.fit(docs).transform(docs)
