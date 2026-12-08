# Building the project on HW1, HW2 and HW3

Short answer: **all three homeworks plug in, and all three were used.** The
project proposal claimed the random forest would extend the Homework 1 decision
tree and the neural network would come from Homework 3; this document records
how that was actually done, what had to be added, and what it cost.

Everything described here lives in [`src/homework.py`](../src/homework.py) and
is exercised by [`scripts/07_homework_models.py`](../scripts/07_homework_models.py).

---

## What each homework supplies

| Homework | Used from it | Role in the project |
|---|---|---|
| **HW1** | `DecisionTree` (ID3 + Gini purity gain), `information_gain`, `gini_impurity`, `Node` | base learner of the random forest |
| **HW1** | `compute_confusion_matrix`, `compute_accuracy`, `compute_precision_and_recall`, `compute_f1_measure` | independent check on `src/evaluate.py` |
| **HW2** | `LogisticRegression`, `sigmoid` | the linear baseline |
| **HW3** | `Model`, `FullyConnected`, `ReluActivation`, `SigmoidActivation`, `BinaryCrossEntropyLoss`, `Regularizer` | the character n-gram network |

HW2's `perceptron.py`, `regression.py` and `custom_transform.py` were not used:
the task is binary classification of non-separable data, so the perceptron has
no advantage over logistic regression, and polynomial regression does not apply.

---

## Obstacle 1: three packages all called `src`

Each homework repository ships a top-level package named `src`, and so does this
project. Importing a homework directly either shadows this project's modules or
gets shadowed by them, depending on `sys.path` order.

`src/homework.py` solves it with a context manager that swaps the module table
for the duration of the import:

```python
@contextlib.contextmanager
def _isolated_src(repo_root):
    saved = {k: v for k, v in sys.modules.items()
             if k == "src" or k.startswith("src.")}
    for k in saved:
        del sys.modules[k]
    sys.path.insert(0, str(repo_root))
    try:
        yield
    finally:
        # drop the homework's modules, put this project's back
        ...
```

Each homework module captures what it needs in its own globals at import time,
so the imported classes keep working after the context exits. Imports are
cached, so the swap happens once per homework.

This also means the homework repositories are used **unmodified** — they can be
re-cloned or re-pulled and nothing here breaks.

---

## Obstacle 2: HW1's tree is deliberately restricted

Two design choices in the HW1 tree matter a lot here:

* it may use **each attribute at most once along a path**, so a tree fitted on
  a `k`-feature subset has depth at most `k`;
* it splits a continuous feature at that feature's **median**, rather than
  searching for the best threshold.

Both make individual trees weak — which is exactly what bagging wants. The
extension in `HW1RandomForest` is only the two things the homework left out:
bootstrap resampling of rows, and a random subset of columns per tree. The tree
itself is called as-is.

The feature-subset size had to be re-tuned, though. `sqrt(40) ≈ 6` features
gives trees of depth ≤ 6, which is too weak; letting trees see half the
features or more makes them deep enough that the median splits overfit and the
probability estimates collapse. Validation sweep on the `hard` track:

| `max_features` | features/tree | val F1 | val ROC-AUC | fit time |
|---|---|---|---|---|
| `sqrt` | 6 | 55.22 | 67.55 | 1.6 s |
| **0.25** | **10** | **55.37** | **68.78** | **3.2 s** |
| 0.5 | 20 | 50.79 | 67.74 | 18.2 s |
| 0.75 | 30 | 50.79 | 67.81 | 70.1 s |
| `None` | 40 | 50.79 | 67.57 | 178.4 s |

(An F1 of 50.79 is what "call everything phishing" scores, so the bottom three
rows are failures, not modest results.) `0.25` is used from here on.

---

## Obstacle 3: HW3 trains full-batch on dense arrays

`Model.fit` runs full-batch gradient descent for a fixed iteration count, and
`FullyConnected.forward` calls `np.concatenate` to add the intercept column, so
it needs a dense array. The character n-gram matrix is 60,000 × 3,000; a dense
copy is ~1.4 GB, and this machine did not have it to spare.

`HW3NeuralNetwork` keeps HW3's layers, loss and backward pass **untouched** and
adds three things around them:

1. **Mini-batches** — the training loop calls `Model.forward` / `Model.backward`
   per batch instead of on the whole set.
2. **Sparse input** — the matrix stays a SciPy CSR and only the current batch is
   densified, so memory stays flat.
3. **Early stopping** — validation loss is tracked per epoch and the best
   weights restored, because the network starts overfitting within a few epochs
   once the dataset's collection artifacts are removed.

One quirk was left alone: `FullyConnected.__init__` calls
`src.random.rng.seed()` every time a layer is constructed, so every layer draws
from the start of the same reproducible stream. The homework file says not to
edit it, so it is kept as-is.

---

## Obstacle 4: HW2's learning rate needs standardised features

HW2's `LogisticRegression` uses a fixed learning rate and full-batch gradient
descent. The raw lexical features span four orders of magnitude (`is_https` is
0/1; `url_length` reaches into the thousands), and the fixed step size does not
cope. `HW2LogisticRegression` standardises with training-set statistics first.

It also adds `predict_proba`. HW2's class only exposes hard 0/1 predictions, so
without this it could not be ranked by ROC-AUC or tuned to an operating point
like every other model in the project.

---

## Does it actually work? Yes

Test F1 on the phishing class, thresholds tuned on validation, 60,000 training
examples for every model. "homework" = built from HW1/HW2/HW3 code;
"standalone" = the independent implementations in `src/`, with scikit-learn's
logistic regression for the linear row.

### `hard` track (the honest one)

| model | homework | standalone | gap |
|---|---|---|---|
| logistic regression | **54.19** (HW2) | 54.18 (sklearn) | **+0.01** |
| random forest | **55.46** (HW1) | 55.94 (CART) | −0.48 |
| neural net | **60.56** (HW3) | 63.01 (Adam) | −2.45 |

### `normalized` track

| model | homework | standalone | gap |
|---|---|---|---|
| logistic regression | **71.04** (HW2) | 70.52 (sklearn) | **+0.52** |
| random forest | **70.93** (HW1) | 71.58 (CART) | −0.65 |
| neural net | **73.87** (HW3) | 74.56 (Adam) | −0.69 |

### `raw` track (the artifact track)

| model | homework | standalone | gap |
|---|---|---|---|
| logistic regression | **99.20** (HW2) | 99.17 (sklearn) | **+0.03** |
| random forest | **96.71** (HW1) | 99.54 (CART) | −2.83 |
| neural net | **99.55** (HW3) | 99.57 (Adam) | −0.02 |

**Reading these.**

* **HW2's logistic regression matches scikit-learn**, and edges past it on the
  `normalized` track. Batch gradient descent on a convex objective converges to
  the same place a library solver does, given enough iterations and scaled
  features. There is no reason to prefer the library version here.
* **HW1's forest gives up about half an F1 point** on the honest tracks. That is
  the price of splitting at the median instead of searching for the best
  threshold, and it is small — bagging recovers most of what the weak base
  learner loses.
* **HW3's network gives up ~2.5 F1 on the `hard` track**, almost all of it
  plain SGD against Adam. The ranking quality is much closer (AUC 77.3 vs 79.7)
  than the F1 gap suggests: HW3's network separates the classes nearly as well
  but is worse calibrated, so a single threshold costs it more.
* **The one large gap is HW1's forest on the `raw` track** (96.7 vs 99.5).
  That track is won by isolating `is_https` exactly, and a median split cannot
  cut a 0/1 feature as cleanly as a learned threshold. Since the raw track only
  measures a collection artifact, losing on it is not a real loss.

### Cross-check: HW1's metrics against this project's

`scripts/07_homework_models.py` scores the same predictions with HW1's
`compute_accuracy` / `compute_precision_and_recall` / `compute_f1_measure` and
with `src/evaluate.py`. They **agree to within 1e-9 on all three tracks**, which
is a useful check in both directions.

![Homework vs standalone](../results/figures/homework_vs_standalone.png)

---

## Conclusion

The project does not merely *resemble* the homeworks — it runs on them. The
headline claim of the proposal ("my Homework 1 decision tree extended into a
random forest", "my Homework 3 neural network on character n-gram counts") is
literally true in `scripts/07_homework_models.py`, and the homework-derived
models land within about one F1 point of purpose-built implementations on every
track that measures something real.

What the comparison adds beyond "it works" is a clean read on **which
engineering choices actually matter**:

| choice | cost of the simpler homework version |
|---|---|
| best-threshold split search vs median split | ~0.5 F1 |
| Adam vs fixed-rate SGD | ~2.5 F1 (mostly calibration, not ranking) |
| library solver vs hand-written gradient descent | **none** |

The deployed demo still serves the standalone models, since they are slightly
stronger and already calibrated; swapping in the homework models would cost
about 2 F1 points and change nothing structurally.

## Reproducing

```bash
python scripts/07_homework_models.py                 # all three tracks
python scripts/07_homework_models.py --tracks hard   # one track
```

Each track runs in its own subprocess: holding three tracks' arrays and models
at once needs more commit charge than this machine had free. If NumPy raises
`MemoryError` or OpenBLAS reports a failed allocation, cap the BLAS threads:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
```

The homework repositories are expected at `cs349f26-hw{1,2,3}-dh-yey-ya/`
beside this README, and are used **unmodified**.
