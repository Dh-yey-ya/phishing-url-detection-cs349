# Hand-Crafted Features vs. Learned Representations for Phishing URL Detection

CS 349 project. A classifier that labels a URL as phishing or legitimate **from
the URL string alone**, used to compare two ideas from class: simple models on
hand-engineered features against a neural network that learns from raw
characters.

Everything compared here is implemented from scratch in NumPy, and the project
**runs on the course homework code**: the random forest is built on HW1's
`DecisionTree`, the linear baseline is HW2's `LogisticRegression`, and the
character n-gram network uses HW3's `Model`/`FullyConnected`/loss classes. The
homework repositories are imported unmodified. scikit-learn appears only as a
correctness check.

See **[docs/HOMEWORK_REUSE.md](docs/HOMEWORK_REUSE.md)** for exactly what came
from where, what had to be extended, and how the homework-derived models
compare to purpose-built ones (short version: within ~1 F1 point).

---

## The headline finding

The published PhiUSIIL dataset contains a decisive **collection artifact**, and
finding it changes every conclusion:

* 100% of legitimate URLs begin with `https://www.`; only 2.4% of phishing ones do.
* 0% of legitimate URLs have a path or query; 28% of phishing ones do.
* 43% of phishing bare domains end in `/`; 0% of legitimate ones do.

A single hand-written rule — *"if it does not start with `https://www.`, call it
phishing"* — scores **98.96% accuracy with 100% precision** on the full dataset.
No machine learning involved. Every model trained on the data as published
scores ~99.5% and is mostly re-deriving that rule.

So the project reports **three tracks** instead of one number:

| track | what it is | honest? |
|---|---|---|
| `raw` | URLs exactly as published | no — measures the artifact |
| `normalized` | scheme and leading `www.` stripped | partly |
| `hard` | bare hostnames, all three artifacts removed | **yes** |

![Track comparison](results/figures/track_summary.png)

### Results on the honest (`hard`) track

Test F1 / ROC-AUC on the phishing class, thresholds tuned on validation:

| model | precision | recall | F1 | ROC-AUC |
|---|---|---|---|---|
| majority class | 0.0 | 0.0 | 0.0 | 50.0 |
| one-rule (no ML) | 34.0 | 100.0 | 50.8 | 50.0 |
| logistic regression | 66.9 | 45.7 | 54.3 | 67.2 |
| decision tree *(mine)* | 62.3 | 46.6 | 53.3 | 68.7 |
| random forest *(mine)* | 65.3 | 49.0 | 56.0 | 71.9 |
| random forest *(scikit-learn)* | 65.4 | 48.2 | 55.5 | 71.2 |
| **char n-gram neural net *(mine)*** | 64.1 | **61.9** | **63.0** | **79.7** |

Built from the homework code instead (same data, same tuning):

| model | source | F1 | ROC-AUC |
|---|---|---|---|
| logistic regression | HW2 `LogisticRegression` | 54.19 | 67.7 |
| random forest | HW1 `DecisionTree` + bagging | 55.46 | 68.9 |
| char n-gram network | HW3 `Model` + layers | 60.56 | 77.3 |

Three things to take from this:

1. **The learned representation wins in-distribution.** The character network
   beats the best hand-crafted-feature model by 7 F1 points and 8 AUC points,
   having been given no features at all.
2. **The forest matches scikit-learn** (56.0 vs 55.5 F1), which is the evidence
   that the from-scratch implementation is correct.
3. **Honest performance is far from solved.** The best model still misses ~38%
   of phishing domains. The 99.5% on the raw track was the artifact, not skill.

### Hand-crafted features are bias-limited; learned ones are not

![Learning curves](results/figures/learning_curve_hard.png)

From 2,000 to 100,000 training examples the random forest moves from F1 0.548
to 0.561 — essentially flat, so its error is **bias**, not variance; more data
cannot help it. The character network goes from 0.575 to 0.635 and is still
climbing. This is the clearest answer the project gives to its own question.

### But hand-crafted features generalise better

Scored against feeds collected independently and *today* (phishing.army and
OpenPhish for phishing, Cisco Umbrella top-1M for legitimate), with structure
matched between the sources:

| model | in-distribution AUC | external AUC |
|---|---|---|
| random forest (hand features) | 71.9 | **68.6** |
| char n-gram net | **79.7** | 64.3 |

The network's advantage **reverses** out of distribution: it learns
dataset-specific character patterns, while length, digit ratio and TLD
risk travel better. Both models still catch ~95% of live OpenPhish hostnames —
they just over-flag heavily (see `results/tables/external_test.txt`).

---

## Running it

```bash
pip install -r requirements.txt

python scripts/00_download_data.py     # PhiUSIIL from UCI (CC BY 4.0)
python scripts/01_prepare_data.py      # dedupe, domain-grouped 70/15/15 splits
python scripts/02_leakage_audit.py     # the artifact evidence above
python scripts/03_train_features.py    # logreg + my tree + my forest + sklearn
python scripts/04_train_nn.py          # char n-gram network
python scripts/05_experiments.py       # bias/variance, learning curves, figures
python scripts/06_external_test.py     # current phishing feeds
python scripts/07_homework_models.py   # the same models built from HW1/HW2/HW3
python -m src.serving                  # build the deployable model bundle
```

Then run the demo locally:

```bash
python app/app.py          # http://127.0.0.1:8080
```

## The demo

A single page: paste a URL, get a 0–100 risk score, the score from each model,
and a list of human-checkable red flags in the URL text (`@` userinfo trick,
brand name outside the registered domain, high-abuse TLD, raw IP host, and so
on).

The models judge the **hostname only**, at an operating point calibrated to a
5% false-positive rate: **83% precision, 47% recall, AUC 80.4** using the
two-model ensemble. The page states this plainly rather than presenting a
verdict as fact.

## Deploying on AWS

**It is deployed and live:**
<https://rg8oyh6ztc.execute-api.us-east-2.amazonaws.com>

(API Gateway HTTP API in front of a Lambda, `us-east-2`. ~1.6 s on the first
request after an idle period, ~0.2 s warm. Costs nothing while idle; tear it
down with `python deploy/deploy_lambda.py --delete`.)

Yes, and an idle demo costs **$0** on the free tier. One command:

```bash
python deploy/deploy_lambda.py --stack phishing-url-checker
```

That builds a 19 MB package, stages it in S3 and deploys a Lambda behind a
public HTTPS Function URL. See [deploy/README-aws.md](deploy/README-aws.md) for
the App Runner / Fargate / EC2 alternatives and the cost comparison.

---

## Layout

```
src/features.py    40 lexical features, RFC 3986 parsing
src/data.py        loading, de-duplication, the three tracks, grouped splits
src/tree.py        from-scratch CART tree + random forest
src/nn.py          from-scratch MLP (ReLU/sigmoid, Adam, early stopping)
src/ngrams.py      from-scratch character n-gram vectoriser
src/evaluate.py    metrics, ROC, threshold selection
src/serving.py     compact model bundle + predictor used by the demo
src/homework.py    loads HW1/HW2/HW3 unmodified and extends them
scripts/           the numbered pipeline above
app/               Flask demo
deploy/            Dockerfile, CloudFormation, Lambda packaging, AWS guide
results/           tables and figures produced by the scripts
docs/FINDINGS.md        the detailed write-up
docs/HOMEWORK_REUSE.md  how the project builds on HW1, HW2 and HW3
```

## Method notes

* **Positive class is phishing.** PhiUSIIL ships `label=1` for *legitimate*;
  it is flipped everywhere here so precision/recall/F1 describe the costly class.
* **Splits are grouped by registrable domain**, so no domain appears in both
  train and test. Without this, hundreds of URLs on one abused host straddle the
  split and the score measures memorisation.
* **Thresholds are tuned on validation, never on test.** At the library default
  of 0.5 the hard-track recall is ~33% purely because the class is a minority.
* **Duplicates removed:** 425 exact-duplicate URLs.

## Data and sources

* PhiUSIIL Phishing URL Dataset — Prasad & Chandra (2024), UCI ML Repository, CC BY 4.0
* phishing.army extended blocklist, OpenPhish community feed, Cisco Umbrella top-1M
  (external validation only; see the caveats in `scripts/06_external_test.py`)
