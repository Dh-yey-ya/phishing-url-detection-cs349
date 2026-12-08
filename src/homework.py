"""Load and extend the CS 349 homework code so this project builds on it.

The three homework repositories each ship a top-level package called `src`,
which is also the name of this project's package. Importing them naively would
shadow this project's modules (or be shadowed by them), so `_isolated_src`
swaps `sys.modules["src"]` and `sys.path` for the duration of the import. Each
homework module keeps its own references in its globals, so the objects stay
usable after the context exits.

What comes from where:

  HW1  DecisionTree (ID3 + Gini purity gain), information_gain, and the
       confusion-matrix / accuracy / precision / recall / F1 metrics.
       EXTENDED here into HW1RandomForest (bootstrap + random feature subsets).
  HW2  LogisticRegression (batch gradient descent on binary cross-entropy).
       EXTENDED here with standardisation and a probability output, so it can
       be scored with ROC-AUC and tuned thresholds.
  HW3  Model / FullyConnected / ReluActivation / SigmoidActivation /
       BinaryCrossEntropyLoss / Regularizer.
       EXTENDED here with mini-batch training, sparse input support and early
       stopping, because HW3's `Model.fit` is full-batch over a dense array and
       the character n-gram matrix does not fit in memory that way.
"""
from __future__ import annotations

import contextlib
import importlib
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HW_DIRS = {
    1: ROOT / "cs349f26-hw1-dh-yey-ya",
    2: ROOT / "cs349f26-hw2-dh-yey-ya",
    3: ROOT / "cs349f26-hw3-dh-yey-ya",
}


def available(hw: int) -> bool:
    d = HW_DIRS.get(hw)
    return bool(d and (d / "src").is_dir())


@contextlib.contextmanager
def _isolated_src(repo_root: Path):
    """Import a homework's `src` package without clobbering this project's."""
    saved = {k: v for k, v in sys.modules.items()
             if k == "src" or k.startswith("src.")}
    for k in saved:
        del sys.modules[k]
    saved_path = list(sys.path)
    sys.path.insert(0, str(repo_root))
    try:
        yield
    finally:
        for k in [k for k in sys.modules if k == "src" or k.startswith("src.")]:
            del sys.modules[k]
        sys.modules.update(saved)
        sys.path[:] = saved_path


_cache: dict = {}


def load(hw: int, *modules):
    """Import `src.<module>` from homework `hw`, cached."""
    key = (hw, modules)
    if key in _cache:
        return _cache[key]
    if not available(hw):
        raise FileNotFoundError(
            f"homework {hw} not found at {HW_DIRS[hw]} - clone it there to use "
            f"the HW-based models")
    with _isolated_src(HW_DIRS[hw]):
        out = tuple(importlib.import_module(f"src.{m}") for m in modules)
    _cache[key] = out
    return out


# ---------------------------------------------------------------- HW1 --------
class HW1RandomForest:
    """Random forest built on the Homework 1 decision tree.

    This is the extension the project proposal described: HW1's `DecisionTree`
    is used unchanged as the base learner, and the ensemble adds the two
    ingredients it lacks - bootstrap resampling of the rows, and a random
    subset of the columns per tree.

    Two properties of the HW1 tree matter here, and both make it a good
    bagging base learner:
      * it may use each attribute at most once along a path, so a tree fitted
        on a k-feature subset has depth at most k - naturally shallow;
      * it splits continuous features at their median rather than searching
        for the best threshold, so individual trees are weak and decorrelated.
    """

    def __init__(self, n_estimators=100, max_features="sqrt", bootstrap=True,
                 random_state=349, feature_names=None, verbose=False):
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.random_state = random_state
        self.feature_names = feature_names
        self.verbose = verbose
        self.trees_ = []        # list of (DecisionTree, feature_index_array)
        self.oob_score_ = None

    def _k(self, d):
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

    def fit(self, X, y):
        (dt_mod,) = load(1, "decision_tree")
        DecisionTree = dt_mod.DecisionTree

        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y).astype(int).ravel()
        n, d = X.shape
        rng = np.random.default_rng(self.random_state)
        names = self.feature_names or [f"f{i}" for i in range(d)]
        k = self._k(d)

        self.trees_ = []
        oob_sum = np.zeros(n)
        oob_cnt = np.zeros(n)

        for b in range(self.n_estimators):
            cols = np.sort(rng.choice(d, size=k, replace=False))
            if self.bootstrap:
                rows = rng.integers(0, n, size=n)
                oob = np.setdiff1d(np.arange(n), rows)
            else:
                rows = np.arange(n)
                oob = np.empty(0, dtype=int)

            tree = DecisionTree(attribute_names=[names[c] for c in cols])
            tree.fit(X[np.ix_(rows, cols)], y[rows])
            self.trees_.append((tree, cols))

            if oob.size:
                oob_sum[oob] += self._tree_predict(tree, cols, X[oob])
                oob_cnt[oob] += 1
            if self.verbose and (b + 1) % 10 == 0:
                print(f"    hw1 tree {b+1}/{self.n_estimators}", flush=True)

        seen = oob_cnt > 0
        if seen.any():
            pred = (oob_sum[seen] / oob_cnt[seen] >= 0.5).astype(int)
            self.oob_score_ = float((pred == y[seen]).mean())
        return self

    @staticmethod
    def _tree_predict(tree, cols, X):
        return np.asarray(tree.predict(X[:, cols])).ravel().astype(float)

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        acc = np.zeros(len(X))
        for tree, cols in self.trees_:
            acc += self._tree_predict(tree, cols, X)
        return acc / len(self.trees_)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)


def hw1_metrics(y_true, y_pred):
    """Score with Homework 1's own metric implementations."""
    (m,) = load(1, "metrics")
    a = np.asarray(y_true).astype(int).ravel()
    p = np.asarray(y_pred).astype(int).ravel()
    precision, recall = m.compute_precision_and_recall(a, p)
    return {
        "accuracy": m.compute_accuracy(a, p),
        "precision": precision,
        "recall": recall,
        "f1": m.compute_f1_measure(a, p),
        "confusion_matrix": m.compute_confusion_matrix(a, p),
    }


# ---------------------------------------------------------------- HW2 --------
class HW2LogisticRegression:
    """Homework 2's LogisticRegression, with standardisation and probabilities.

    HW2's class trains with full-batch gradient descent and only exposes hard
    0/1 predictions. Features are standardised here (its fixed learning rate
    diverges badly on raw URL-length features, which span four orders of
    magnitude), and `predict_proba` is added so the model can be ranked by
    ROC-AUC and tuned to an operating point like every other model here.
    """

    def __init__(self, learning_rate=0.5, max_iter=3000):
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.mu_ = None
        self.sd_ = None
        self.model_ = None
        self.n_iters_ = None

    def fit(self, X, y):
        (lr_mod,) = load(2, "logistic_regression")
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y).astype(int).reshape(-1, 1)
        self.mu_ = X.mean(axis=0)
        sd = X.std(axis=0)
        sd[sd == 0] = 1.0
        self.sd_ = sd
        self.model_ = lr_mod.LogisticRegression(
            learning_rate=self.learning_rate, max_iter=self.max_iter)
        self.n_iters_ = self.model_.fit((X - self.mu_) / self.sd_, y)
        self._sigmoid = lr_mod.sigmoid
        return self

    def predict_proba(self, X):
        X = (np.asarray(X, dtype=np.float64) - self.mu_) / self.sd_
        X = self.model_.add_intercept(X)
        return self._sigmoid(X @ self.model_.weights).ravel()

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)


# ---------------------------------------------------------------- HW3 --------
class HW3NeuralNetwork:
    """Homework 3's layer/loss framework, trained with mini-batch SGD.

    The layers, the loss and the backward pass are HW3's own code, untouched:
    `FullyConnected`, `ReluActivation`, `SigmoidActivation`,
    `BinaryCrossEntropyLoss`, `Regularizer` and `Model`.

    Three things are added, all of which HW3 deliberately left out because the
    homework datasets are tiny:

      * **Mini-batches.** `Model.fit` runs full-batch gradient descent for a
        fixed number of iterations. The character n-gram matrix here is
        60,000 x 1,000; a dense full-batch pass is ~480 MB per forward
        activation and converges slowly. Batches are drawn here instead, and
        `Model.forward` / `Model.backward` are called per batch.
      * **Sparse input.** `FullyConnected.forward` calls `np.concatenate`, so
        it needs a dense array. The n-gram matrix is kept sparse and only the
        current batch is densified, which keeps memory flat.
      * **Early stopping.** Validation loss is tracked each epoch and the best
        weights are restored at the end, since the network starts overfitting
        within a few epochs once the dataset's collection artifacts are gone.

    Note on HW3's weight init: `FullyConnected.__init__` calls
    `src.random.rng.seed()` every time it is constructed, so each layer draws
    from the same reproducible stream. That is the homework's design (the file
    says not to edit it) and is kept as-is.
    """

    def __init__(self, hidden=(256, 64), learning_rate=0.5, epochs=25,
                 batch_size=256, l2_alpha=0.0, patience=4, seed=349,
                 verbose=True):
        self.hidden = tuple(hidden)
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.l2_alpha = l2_alpha
        self.patience = patience
        self.seed = seed
        self.verbose = verbose
        self.model_ = None
        self.history_ = {"train_loss": [], "val_loss": [], "val_auc": []}

    # -- helpers -------------------------------------------------------------
    @staticmethod
    def _dense(X, rows=None):
        import scipy.sparse as sp
        Xb = X[rows] if rows is not None else X
        if sp.issparse(Xb):
            Xb = Xb.toarray()
        return np.asarray(Xb, dtype=np.float64)

    def _build(self, d):
        layers_mod, loss_mod, reg_mod, model_mod = load(
            3, "layers", "loss", "regularization", "model")
        reg = (reg_mod.Regularizer(alpha=self.l2_alpha, penalty="l2")
               if self.l2_alpha else None)
        layers = []
        prev = d
        for h in self.hidden:
            layers.append(layers_mod.FullyConnected(prev, h, regularizer=reg))
            layers.append(layers_mod.ReluActivation())
            prev = h
        layers.append(layers_mod.FullyConnected(prev, 1, regularizer=reg))
        layers.append(layers_mod.SigmoidActivation())
        self._FullyConnected = layers_mod.FullyConnected
        return model_mod.Model(layers, loss_mod.BinaryCrossEntropyLoss(),
                               learning_rate=self.learning_rate)

    def _weights(self):
        return [l.weights.copy() for l in self.model_.layers
                if isinstance(l, self._FullyConnected)]

    def _restore(self, ws):
        it = iter(ws)
        for l in self.model_.layers:
            if isinstance(l, self._FullyConnected):
                l.weights = next(it).copy()

    # -- api -----------------------------------------------------------------
    def fit(self, X, y, X_val=None, y_val=None):
        from src.evaluate import roc_auc
        y = np.asarray(y, dtype=np.float64).reshape(-1, 1)
        n, d = X.shape
        self.model_ = self._build(d)
        rng = np.random.default_rng(self.seed)

        best = (np.inf, None)
        bad = 0
        for ep in range(self.epochs):
            perm = rng.permutation(n)
            total = 0.0
            for s in range(0, n, self.batch_size):
                idx = perm[s:s + self.batch_size]
                Xb = self._dense(X, idx)
                yb = y[idx]
                pred = self.model_.forward(Xb)
                # HW3's loss .forward returns the SUMMED loss over the batch
                total += float(self.model_.loss.forward(pred, yb))
                self.model_.backward(pred, yb)
            train_loss = total / n
            self.history_["train_loss"].append(train_loss)

            msg = f"  epoch {ep+1:3d}/{self.epochs}  train_loss={train_loss:.4f}"
            if X_val is not None:
                pv = np.clip(self.predict_proba(X_val), 1e-9, 1 - 1e-9)
                yv = np.asarray(y_val, dtype=np.float64).ravel()
                vl = float(-np.mean(yv * np.log(pv) + (1 - yv) * np.log(1 - pv)))
                va = roc_auc(yv, pv)
                self.history_["val_loss"].append(vl)
                self.history_["val_auc"].append(va)
                msg += f"  val_loss={vl:.4f}  val_auc={va:.4f}"
                if vl < best[0] - 1e-5:
                    best, bad = (vl, self._weights()), 0
                else:
                    bad += 1
            if self.verbose:
                print(msg, flush=True)
            if X_val is not None and bad >= self.patience:
                if self.verbose:
                    print(f"  early stop at epoch {ep+1}", flush=True)
                break

        if best[1] is not None:
            self._restore(best[1])
        return self

    def predict_proba(self, X, chunk=4096):
        out = np.empty(X.shape[0], dtype=np.float64)
        for s in range(0, X.shape[0], chunk):
            idx = slice(s, min(s + chunk, X.shape[0]))
            out[idx] = self.model_.forward(self._dense(X, idx)).ravel()
        return out

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)
