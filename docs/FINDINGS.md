# Findings

Detailed write-up of the experiments. Numbers come from `results/tables/`;
figures from `results/figures/`. Every table is reproducible with the numbered
scripts in `scripts/`.

---

## 1. The dataset does not measure what it appears to measure

PhiUSIIL contains 235,795 URLs (134,850 legitimate, 100,945 phishing); 425
exact duplicates were removed, leaving 235,370.

`scripts/02_leakage_audit.py` compares the surface form of the two classes:

| property | legitimate | phishing |
|---|---|---|
| starts with `https://` | 100.00% | 48.63% |
| starts with `https://www.` | 100.00% | 2.43% |
| has a path or query | 0.00% | 28.36% |
| mean URL length | 27.2 | 46.2 |
| max URL length | 58 | 6,097 |

Every legitimate URL is a bare domain in `https://www.` form. None has a path.
This is a property of how the two classes were *collected* — the legitimate
list was normalised, the phishing list was captured as-found — not a property
of phishing.

The consequence is stark. The rule

> if the URL does not start with `https://www.`, call it phishing

achieves **98.96% accuracy and 100% precision** across the whole dataset. Any
reported accuracy at or below ~99% on raw PhiUSIIL is therefore not evidence
that a model learned anything about phishing.

A third artifact survives naive de-biasing: among bare-domain URLs, **43.4% of
phishing ones end in `/` and 0% of legitimate ones do**. The first version of
the "hard" track here still leaked through it, and `path_length` showed up as a
top feature on a track that was supposed to contain no paths — which is how it
was caught.

### The three tracks

| track | transformation | n | phishing rate |
|---|---|---|---|
| `raw` | none | 235,370 | 42.7% |
| `normalized` | strip scheme and leading `www.` | 235,370 | 42.7% |
| `hard` | bare hostname only (no scheme, no `www.`, no trailing `/`), both classes restricted to bare domains | 204,405 | 34.0% |

All splits are stratified 70/15/15 **and grouped by registrable domain**, so no
domain appears on both sides. This matters: phishing campaigns put hundreds of
URLs on one abused host, and an ungrouped split lets the model memorise hosts.

---

## 2. Model comparison

Test metrics on the phishing class, decision thresholds chosen on validation
(never on test).

### `raw` track — what the artifact buys you

| model | acc | precision | recall | F1 | AUC |
|---|---|---|---|---|---|
| one-rule (no ML) | 98.4 | 100.0 | 96.3 | 98.1 | 98.2 |
| logistic regression | 99.3 | 99.8 | 98.6 | 99.2 | 99.5 |
| random forest *(mine)* | 99.6 | 99.9 | 99.2 | 99.5 | 99.8 |
| char n-gram net *(mine)* | 99.6 | 99.9 | 99.2 | 99.6 | 99.8 |

Every model lands within 1.5 F1 points of a one-line string test. The top
feature of the forest is `is_https` (24.6% of total importance) followed by
`n_slashes` and `path_length` — precisely the three artifacts.

### `hard` track — the honest comparison

| model | acc | precision | recall | F1 | AUC |
|---|---|---|---|---|---|
| majority class | 66.0 | 0.0 | 0.0 | 0.0 | 50.0 |
| one-rule | 34.0 | 34.0 | 100.0 | 50.8 | 50.0 |
| logistic regression | 73.8 | 66.9 | 45.7 | 54.3 | 67.2 |
| decision tree *(mine)* | 72.2 | 62.3 | 46.6 | 53.3 | 68.7 |
| random forest *(mine)* | 73.8 | 65.3 | 49.0 | 56.0 | 71.9 |
| random forest *(sklearn)* | 73.7 | 65.4 | 48.2 | 55.5 | 71.2 |
| **char n-gram net *(mine)*** | 75.2 | 64.1 | **61.9** | **63.0** | **79.7** |
| ensemble (mean of the two) | 75.1 | 63.1 | 64.7 | 63.9 | 80.4 |

The from-scratch forest and scikit-learn's agree to within 0.5 F1 — the
implementation check the proposal asked for. The from-scratch forest takes ~65 s
to fit 150 trees where scikit-learn takes ~5 s; the gap is Python-level tree
recursion against compiled Cython, not an algorithmic difference.

On the `hard` track the forest's top features are `digit_ratio`, `n_digits`,
`host_digit_ratio`, `host_length`, `n_dots` and `tld_length` — plausible
phishing signals rather than collection artifacts, which is the sign the track
is doing its job.

---

## 3. Bias and variance

![Depth](../results/figures/depth_bias_variance_hard.png)

Growing a single tree from depth 2 to depth 30 on 40,000 examples:

| depth | leaves | train F1 | val F1 |
|---|---|---|---|
| 2 | 4 | 0.714 | 0.104 |
| 8 | 118 | 0.852 | 0.438 |
| 16 | 887 | 0.868 | 0.459 |
| 30 | 1,589 | 0.871 | 0.461 |

Train F1 climbs to 0.871 while validation F1 saturates at 0.461 — a 0.41 gap
that is pure variance. Depth alone cannot close it.

![Trees](../results/figures/ntrees_hard.png)

Averaging over trees is what reduces that variance. Validation AUC rises
0.661 → 0.721 from 1 to 50 trees, then is flat (0.720 at 100, 0.721 at 200).
Past ~50 trees the ensemble buys nothing but compute — the classic result that
bagging reduces variance and then stops.

### Learning curves — the central result

| train size | forest F1 | char-net F1 |
|---|---|---|
| 2,000 | 0.548 | 0.575 |
| 10,000 | 0.554 | 0.595 |
| 25,000 | 0.558 | 0.619 |
| 50,000 | 0.560 | 0.628 |
| 100,000 | 0.561 | 0.635 |

A 50× increase in training data moves the hand-crafted-feature forest by
**0.013 F1**. Its error is bias: 40 hand-chosen numbers cannot express what
separates the classes, so more examples do not help. The character network gains
0.060 F1 over the same range and has not plateaued.

This is the project's answer to its own question. Hand-crafted features are
competitive when data is scarce (and far cheaper to compute and to explain), but
they impose a ceiling. Learned representations start no better, scale past them,
and keep going.

![NN training](../results/figures/nn_training_curves.png)

The network overfits quickly once the artifacts are gone — validation loss turns
up after 2–3 epochs on the `hard` track while training loss keeps falling, so
early stopping (patience 4, best-weights restore) does the regularising work.

---

## 4. Generalisation to current phishing

`scripts/06_external_test.py` scores the `hard`-track models against data they
have never seen, collected from different sources and refreshed daily:
phishing.army (phishing domains) and OpenPhish (live phishing URLs) against
Cisco Umbrella top-1M (legitimate). Anything appearing in PhiUSIIL, or in the
opposing feed, is removed first.

**The comparison has to be set up carefully.** Umbrella is 86% subdomain
hostnames (`cf.prd.media.h264.io`) while PhiUSIIL's legitimate class is 86% bare
registrable domains. Compared as-collected, both models score *below chance*
(AUC 35.8 and 42.1) — but that number mostly measures the structural mismatch,
not the models. Restricting both sides to two-label domains:

| model | PhiUSIIL hard AUC | external AUC | external F1 |
|---|---|---|---|
| random forest (hand features) | 71.9 | **68.6** | 62.0 |
| char n-gram net | **79.7** | 64.3 | 49.6 |

**The ranking reverses.** The character network is clearly better on held-out
PhiUSIIL and clearly worse on independent data. It has learned character
patterns specific to how this dataset's phishing URLs were generated; the
hand-crafted features — length, digit ratio, subdomain count, TLD risk — are
coarser but transfer.

On the 299 unseen hostnames in today's OpenPhish feed, recall is high: the
forest flags 95.7% and the network 93.6%. The models are not blind to current
phishing. What they lack is specificity — at these thresholds they also flag a
large share of ordinary domains, which is why the demo ships a threshold
calibrated to a 5% false-positive rate instead of the F1-optimal one.

---

## 5. Does the project actually run on HW1, HW2 and HW3?

Yes, all three, and the homework versions are close to purpose-built ones.
`scripts/07_homework_models.py` rebuilds each model family from the homework
repositories (imported unmodified) and scores it exactly like the others.
Test F1 on the phishing class, 60,000 training examples:

| model family | from homework | standalone | gap |
|---|---|---|---|
| logistic regression (`hard`) | 54.19 (HW2) | 54.18 (sklearn) | +0.01 |
| random forest (`hard`) | 55.46 (HW1) | 55.94 (CART) | -0.48 |
| neural net (`hard`) | 60.56 (HW3) | 63.01 (Adam) | -2.45 |
| logistic regression (`normalized`) | 71.04 (HW2) | 70.52 (sklearn) | +0.52 |
| random forest (`normalized`) | 70.93 (HW1) | 71.58 (CART) | -0.65 |
| neural net (`normalized`) | 73.87 (HW3) | 74.56 (Adam) | -0.69 |

The gaps isolate which engineering choices earn their keep: searching for the
best split threshold instead of using the median is worth about half an F1
point; Adam instead of a fixed learning rate is worth about 2.5 on the `hard`
track (and much less in AUC terms, 79.7 vs 77.3 - HW3's network ranks almost as
well but is worse calibrated, so one threshold costs it more); and a library
solver over hand-written batch gradient descent is worth nothing at all.

Three things had to be extended rather than used as-is: HW1's forest needed its
feature-subset size re-tuned (its trees use each attribute once and split at the
median, so `sqrt` features makes them too weak and half the features makes them
overfit); HW3 needed mini-batching, sparse input and early stopping, because
`Model.fit` is full-batch over a dense array and the n-gram matrix is 60,000 x
3,000; and HW2 needed standardised features, because its fixed learning rate
cannot handle inputs spanning four orders of magnitude.

As a cross-check, HW1's own metric functions were run against `src/evaluate.py`
on the same predictions: they **agree to within 1e-9** on all three tracks.

Full detail in [HOMEWORK_REUSE.md](HOMEWORK_REUSE.md).

---

## 6. What I would do next

* **Public-suffix-correct parsing.** `_registrable_parts()` treats the last
  label as the TLD, which mis-counts subdomains for `.co.uk` and friends. A real
  public-suffix list would sharpen `n_subdomains` and the grouping key.
* **A dataset built to avoid this.** The right fix is not de-biasing after the
  fact but sampling both classes from the same pipeline at the same time.
* **Character CNN rather than n-gram counts.** URLNet-style convolutions keep
  character *order*, which bag-of-n-grams discards.
* **Calibration.** The probabilities are not calibrated; Platt scaling or
  isotonic regression would make the risk score mean something.
* **Drift monitoring.** The external gap is the number to watch over time, not
  the test-split score.

---

## 7. Answering the proposal's stated concerns

> *(1) if accuracy is near 100%, the model may be using shortcuts in how the
> data was collected, so I will inspect top features and test on recent
> phishing URLs*

Confirmed, and worse than expected: three separate artifacts, one of which
gives 98.96% accuracy with no learning at all. Feature importance pointed
straight at it (`is_https` on the raw track, `path_length` on a track that
should have had no paths). The external test is in §4.

> *(2) training time for my own neural network on long URL inputs*

Not a problem. Keeping the n-gram matrix sparse (SciPy CSR) and doing the first
layer as a sparse matrix product trains 60,000 URLs × 3,000 n-grams in well
under a minute on CPU. The from-scratch *forest* was the slow part, and only
after the first implementation was fixed to pass row indices instead of copying
the feature matrix at every node.

> *(3) drift, as phishing tactics change over time*

Measured rather than assumed, in §4. The in-distribution ranking of the two
model families does not survive contact with current data.

> *recall matters more than accuracy when a missed phishing link costs more
> than a false alarm*

True, and the thresholds make it concrete. On the hard track the same forest gives:

| operating point | recall | precision | false-positive rate |
|---|---|---|---|
| default 0.5 cut | 26.7% | 96.7% | 0.5% |
| tuned for F1 | 49.0% | 65.3% | 13.4% |
| pushed to 95% recall | 94.4% | 35.8% | **87.6%** |

Buying recall is ruinously expensive here: catching 95% of phishing means
flagging 88% of legitimate sites, which at web scale is unusable. That is the
real lesson. Recall matters more than accuracy, but precision decides whether
anyone can deploy the thing - which is why the demo ships the 5%-false-positive
threshold (83% precision, 47% recall) rather than the F1-optimal one.
