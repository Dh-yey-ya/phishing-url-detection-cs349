"""From-scratch CART decision tree and random forest.

Extends the Homework 1 decision tree with the three ingredients that make a
random forest: bootstrap resampling, a random feature subset at each split, and
majority/probability averaging over the ensemble.

Split search is vectorised: for each candidate feature the samples are sorted
once and every threshold is scored simultaneously from prefix sums of the class
counts, which is what makes a pure-NumPy forest tractable on ~10^5 rows.
"""
from __future__ import annotations

import numpy as np


class _Node:
    __slots__ = ("feature", "threshold", "left", "right", "proba", "n")

    def __init__(self):
        self.feature = -1
        self.threshold = 0.0
        self.left = None
        self.right = None
        self.proba = 0.0   # P(y=1) at a leaf
        self.n = 0

    @property
    def is_leaf(self) -> bool:
        return self.left is None


def _best_split(X, y, idx, feat_idx, min_samples_leaf):
    """Best Gini split over rows `idx`. Returns (gain, feature, threshold).

    Only one COLUMN of the node's rows is materialised at a time, so memory use
    is O(n_node) rather than O(n_node * n_features) per node.
    """
    n = idx.shape[0]
    ys_all = y[idx]
    n_pos = int(ys_all.sum())
    if n_pos == 0 or n_pos == n:
        return 0.0, -1, 0.0
    parent_gini = 1.0 - (n_pos / n) ** 2 - ((n - n_pos) / n) ** 2

    best_gain, best_f, best_t = 0.0, -1, 0.0
    for f in feat_idx:
        col = X[idx, f]
        order = np.argsort(col, kind="stable")
        xs, ys = col[order], ys_all[order]

        diff = np.flatnonzero(xs[1:] != xs[:-1])
        if diff.size == 0:
            continue
        k = diff + 1
        valid = (k >= min_samples_leaf) & (n - k >= min_samples_leaf)
        if not valid.any():
            continue
        k = k[valid]

        left_pos = np.cumsum(ys)[k - 1]
        right_pos = n_pos - left_pos
        nl = k.astype(np.float64)
        nr = float(n) - nl

        gini_l = 1.0 - (left_pos / nl) ** 2 - ((nl - left_pos) / nl) ** 2
        gini_r = 1.0 - (right_pos / nr) ** 2 - ((nr - right_pos) / nr) ** 2
        gain = parent_gini - (nl * gini_l + nr * gini_r) / n

        j = int(np.argmax(gain))
        if gain[j] > best_gain:
            best_gain = float(gain[j])
            best_f = int(f)
            i = k[j]
            best_t = float((xs[i - 1] + xs[i]) / 2.0)
    return best_gain, best_f, best_t


class DecisionTree:
    """CART classifier with Gini impurity (Homework 1, extended)."""

    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 max_features=None, min_impurity_decrease=0.0, random_state=None):
        self.max_depth = max_depth if max_depth is not None else 2**31
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.min_impurity_decrease = min_impurity_decrease
        self.random_state = random_state
        self.root = None
        self.n_features_ = 0
        self.feature_importances_ = None

    def _n_feat(self, d):
        mf = self.max_features
        if mf is None:
            return d
        if mf == "sqrt":
            return max(1, int(np.sqrt(d)))
        if mf == "log2":
            return max(1, int(np.log2(d)))
        if isinstance(mf, float):
            return max(1, int(mf * d))
        return min(int(mf), d)

    def fit(self, X, y, sample_idx=None):
        """Fit on X[sample_idx] (default: all rows) without copying X."""
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        self.n_features_ = X.shape[1]
        self._rng = np.random.default_rng(self.random_state)
        self._imp = np.zeros(self.n_features_)
        idx = (np.arange(len(y)) if sample_idx is None
               else np.asarray(sample_idx, dtype=np.int64))
        self.root = self._build(X, y, idx, depth=0)
        total = self._imp.sum()
        self.feature_importances_ = self._imp / total if total > 0 else self._imp
        return self

    def _build(self, X, y, idx, depth):
        node = _Node()
        node.n = int(idx.shape[0])
        node.proba = float(y[idx].mean()) if node.n else 0.0

        if (depth >= self.max_depth or node.n < self.min_samples_split
                or node.proba in (0.0, 1.0)):
            return node

        d = X.shape[1]
        k = self._n_feat(d)
        feat_idx = (np.arange(d) if k == d
                    else self._rng.choice(d, size=k, replace=False))

        gain, f, t = _best_split(X, y, idx, feat_idx, self.min_samples_leaf)
        if f < 0 or gain <= self.min_impurity_decrease:
            return node

        mask = X[idx, f] <= t
        if mask.all() or (~mask).all():
            return node

        self._imp[f] += node.n * gain
        node.feature, node.threshold = f, t
        node.left = self._build(X, y, idx[mask], depth + 1)
        node.right = self._build(X, y, idx[~mask], depth + 1)
        return node

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        out = np.empty(len(X), dtype=np.float64)
        self._descend(self.root, X, np.arange(len(X)), out)
        return out

    def _descend(self, node, X, idx, out):
        # iterative to avoid deep recursion on large trees
        stack = [(node, idx)]
        while stack:
            nd, ix = stack.pop()
            if ix.size == 0:
                continue
            if nd.is_leaf:
                out[ix] = nd.proba
                continue
            m = X[ix, nd.feature] <= nd.threshold
            stack.append((nd.left, ix[m]))
            stack.append((nd.right, ix[~m]))

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)

    def depth(self):
        def _d(n):
            return 0 if n.is_leaf else 1 + max(_d(n.left), _d(n.right))
        return _d(self.root)

    def n_leaves(self):
        def _c(n):
            return 1 if n.is_leaf else _c(n.left) + _c(n.right)
        return _c(self.root)


class RandomForest:
    """Bootstrap aggregation of DecisionTrees with random feature subsets."""

    def __init__(self, n_estimators=100, max_depth=None, min_samples_split=2,
                 min_samples_leaf=1, max_features="sqrt", bootstrap=True,
                 random_state=None, verbose=False):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.random_state = random_state
        self.verbose = verbose
        self.trees = []
        self.oob_score_ = None
        self.feature_importances_ = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        n, d = X.shape
        rng = np.random.default_rng(self.random_state)
        self.trees = []
        oob_sum = np.zeros(n)
        oob_cnt = np.zeros(n)

        for b in range(self.n_estimators):
            seed = int(rng.integers(0, 2**31 - 1))
            if self.bootstrap:
                idx = rng.integers(0, n, size=n)
                oob = np.setdiff1d(np.arange(n), idx, assume_unique=False)
            else:
                idx = np.arange(n)
                oob = np.empty(0, dtype=int)

            t = DecisionTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                random_state=seed,
            ).fit(X, y, sample_idx=idx)
            self.trees.append(t)

            if oob.size:
                oob_sum[oob] += t.predict_proba(X[oob])
                oob_cnt[oob] += 1
            if self.verbose and (b + 1) % 10 == 0:
                print(f"    tree {b+1}/{self.n_estimators}", flush=True)

        seen = oob_cnt > 0
        if seen.any():
            oob_pred = (oob_sum[seen] / oob_cnt[seen] >= 0.5).astype(int)
            self.oob_score_ = float((oob_pred == y[seen]).mean())

        imps = np.array([t.feature_importances_ for t in self.trees])
        self.feature_importances_ = imps.mean(axis=0)
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        acc = np.zeros(len(X))
        for t in self.trees:
            acc += t.predict_proba(X)
        return acc / len(self.trees)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)
