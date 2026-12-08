"""From-scratch feed-forward neural network (Homework 3, extended).

Pure NumPy: ReLU hidden layers, sigmoid output, binary cross-entropy loss,
Adam optimiser, L2 weight decay and early stopping. The first layer accepts a
SciPy sparse matrix so character n-gram input stays memory-cheap.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse


def _relu(z):
    return np.maximum(z, 0.0)


def _sigmoid(z):
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


class NeuralNet:
    def __init__(self, hidden=(256, 64), lr=1e-3, batch_size=256, epochs=30,
                 l2=1e-5, patience=4, random_state=349, verbose=True,
                 class_weight=None):
        self.hidden = tuple(hidden)
        self.lr = lr
        self.batch_size = batch_size
        self.epochs = epochs
        self.l2 = l2
        self.patience = patience
        self.random_state = random_state
        self.verbose = verbose
        self.class_weight = class_weight
        self.history_ = {"train_loss": [], "val_loss": [], "val_auc": []}

    # -- parameter init -------------------------------------------------------
    def _init_params(self, d):
        rng = np.random.default_rng(self.random_state)
        sizes = (d,) + self.hidden + (1,)
        self.W, self.b = [], []
        for i in range(len(sizes) - 1):
            fan_in = sizes[i]
            scale = np.sqrt(2.0 / fan_in)          # He init for ReLU
            self.W.append(rng.normal(0, scale, size=(sizes[i], sizes[i + 1])))
            self.b.append(np.zeros(sizes[i + 1]))
        self._mW = [np.zeros_like(w) for w in self.W]
        self._vW = [np.zeros_like(w) for w in self.W]
        self._mb = [np.zeros_like(b) for b in self.b]
        self._vb = [np.zeros_like(b) for b in self.b]
        self._t = 0

    # -- forward / backward ---------------------------------------------------
    def _forward(self, X):
        acts = [X]
        a = X
        L = len(self.W)
        for i in range(L):
            z = (a @ self.W[i]) if sparse.issparse(a) else a.dot(self.W[i])
            z = np.asarray(z) + self.b[i]
            a = _sigmoid(z) if i == L - 1 else _relu(z)
            acts.append(a)
        return acts

    def _backward(self, acts, y, w):
        L = len(self.W)
        n = len(y)
        gW = [None] * L
        gb = [None] * L
        # dL/dz at output for BCE + sigmoid, with per-sample weights
        delta = (acts[-1].ravel() - y) * w
        delta = delta[:, None] / n
        for i in range(L - 1, -1, -1):
            a_prev = acts[i]
            if sparse.issparse(a_prev):
                gW[i] = np.asarray(a_prev.T @ delta)
            else:
                gW[i] = a_prev.T @ delta
            gb[i] = delta.sum(axis=0)
            gW[i] += self.l2 * self.W[i]
            if i > 0:
                delta = (delta @ self.W[i].T) * (acts[i] > 0)
        return gW, gb

    def _adam(self, gW, gb, b1=0.9, b2=0.999, eps=1e-8):
        self._t += 1
        t = self._t
        for i in range(len(self.W)):
            self._mW[i] = b1 * self._mW[i] + (1 - b1) * gW[i]
            self._vW[i] = b2 * self._vW[i] + (1 - b2) * (gW[i] ** 2)
            mh = self._mW[i] / (1 - b1 ** t)
            vh = self._vW[i] / (1 - b2 ** t)
            self.W[i] -= self.lr * mh / (np.sqrt(vh) + eps)

            self._mb[i] = b1 * self._mb[i] + (1 - b1) * gb[i]
            self._vb[i] = b2 * self._vb[i] + (1 - b2) * (gb[i] ** 2)
            mhb = self._mb[i] / (1 - b1 ** t)
            vhb = self._vb[i] / (1 - b2 ** t)
            self.b[i] -= self.lr * mhb / (np.sqrt(vhb) + eps)

    # -- api ------------------------------------------------------------------
    def _weights_for(self, y):
        if not self.class_weight:
            return np.ones(len(y))
        if self.class_weight == "balanced":
            pos = y.mean()
            w1 = 0.5 / max(pos, 1e-9)
            w0 = 0.5 / max(1 - pos, 1e-9)
            return np.where(y == 1, w1, w0)
        return np.where(y == 1, float(self.class_weight), 1.0)

    def fit(self, X, y, X_val=None, y_val=None):
        y = np.asarray(y, dtype=np.float64)
        n, d = X.shape
        self._init_params(d)
        rng = np.random.default_rng(self.random_state)
        sw = self._weights_for(y)

        best = (np.inf, None)
        bad = 0
        for ep in range(self.epochs):
            perm = rng.permutation(n)
            tot = 0.0
            for s in range(0, n, self.batch_size):
                idx = perm[s:s + self.batch_size]
                xb = X[idx]
                yb, wb = y[idx], sw[idx]
                acts = self._forward(xb)
                p = np.clip(acts[-1].ravel(), 1e-9, 1 - 1e-9)
                loss = -np.mean(wb * (yb * np.log(p) + (1 - yb) * np.log(1 - p)))
                tot += loss * len(idx)
                gW, gb = self._backward(acts, yb, wb)
                self._adam(gW, gb)
            tr = tot / n
            self.history_["train_loss"].append(tr)

            msg = f"  epoch {ep+1:3d}/{self.epochs}  train_loss={tr:.4f}"
            if X_val is not None:
                pv = np.clip(self.predict_proba(X_val), 1e-9, 1 - 1e-9)
                yv = np.asarray(y_val, dtype=np.float64)
                vl = -np.mean(yv * np.log(pv) + (1 - yv) * np.log(1 - pv))
                from src.evaluate import roc_auc
                va = roc_auc(yv, pv)
                self.history_["val_loss"].append(vl)
                self.history_["val_auc"].append(va)
                msg += f"  val_loss={vl:.4f}  val_auc={va:.4f}"
                if vl < best[0] - 1e-5:
                    best = (vl, ([w.copy() for w in self.W],
                                 [b.copy() for b in self.b]))
                    bad = 0
                else:
                    bad += 1
            if self.verbose:
                print(msg, flush=True)
            if X_val is not None and bad >= self.patience:
                if self.verbose:
                    print(f"  early stop at epoch {ep+1}", flush=True)
                break

        if best[1] is not None:
            self.W, self.b = best[1]
        return self

    def predict_proba(self, X):
        return self._forward(X)[-1].ravel()

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)
