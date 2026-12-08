"""Rebuild the project's models on top of the CS 349 homework code.

For each track this trains three homework-derived models and compares them
against the standalone implementations in src/:

  HW2 LogisticRegression  (hand features)   vs  scikit-learn LogisticRegression
  HW1 DecisionTree -> forest (hand features) vs src.tree.RandomForest  (CART)
  HW3 Model/layers (char n-grams)           vs  src.nn.NeuralNet

It also checks that Homework 1's own metric functions agree with this
project's `src.evaluate`, which is a useful consistency check in both
directions.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sklearn.linear_model import LogisticRegression              # noqa: E402

from src.data import TRACKS                                       # noqa: E402
from src.evaluate import (HEADER, best_f1_threshold, format_row,  # noqa: E402
                          metrics)
from src.features import FEATURE_NAMES                            # noqa: E402
from src.homework import (HW1RandomForest, HW2LogisticRegression,  # noqa: E402
                          HW3NeuralNetwork, available, hw1_metrics)
from src.ngrams import CharNgramVectorizer                        # noqa: E402
from src.nn import NeuralNet                                      # noqa: E402
from src.pipeline import load_track, standardize                  # noqa: E402
from src.tree import RandomForest                                 # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "results" / "tables"
FIG = ROOT / "results" / "figures"


def run_track(track, args):
    d = load_track(track)
    ytr_all = d["train"]["y"]
    yva, yte = d["val"]["y"], d["test"]["y"]

    rng = np.random.default_rng(args.seed)
    n_sub = min(args.subsample, len(ytr_all))
    idx = rng.choice(len(ytr_all), n_sub, replace=False)
    Xtr, ytr = d["train"]["X"][idx], ytr_all[idx]
    Xva, Xte = d["val"]["X"], d["test"]["X"]
    txt_tr = [str(s) for s in d["train"]["text"][idx]]

    results, timings = {}, {}

    def score(name, sv, st, fit_s=None):
        thr, _ = best_f1_threshold(yva, sv)
        m = metrics(yte, (st >= thr).astype(int), st)
        m["threshold"] = thr
        if fit_s is not None:
            m["fit_s"] = fit_s
        results[name] = m
        print(format_row(name, m), flush=True)
        return m

    print(f"\n{'='*92}\nTRACK: {track}  (train subsample n={n_sub:,})\n{'='*92}")
    print(HEADER)
    print("-" * len(HEADER))

    # --- linear baselines ---------------------------------------------------
    (Str, Sva, Ste), _ = standardize(Xtr, Xva, Xte)
    t0 = time.time()
    sk = LogisticRegression(max_iter=2000).fit(Str, ytr)
    timings["sklearn_logreg"] = time.time() - t0
    score("sklearn logreg", sk.predict_proba(Sva)[:, 1], sk.predict_proba(Ste)[:, 1],
          timings["sklearn_logreg"])
    del Str, Sva, Ste, sk

    t0 = time.time()
    hw2 = HW2LogisticRegression(learning_rate=args.lr2, max_iter=args.iter2).fit(Xtr, ytr)
    timings["hw2_logreg"] = time.time() - t0
    m = score("HW2 logreg", hw2.predict_proba(Xva), hw2.predict_proba(Xte),
              timings["hw2_logreg"])
    m["n_iters"] = int(hw2.n_iters_)

    # --- forests ------------------------------------------------------------
    t0 = time.time()
    mine = RandomForest(n_estimators=args.trees, max_depth=18, min_samples_leaf=2,
                        max_features="sqrt", random_state=args.seed).fit(Xtr, ytr)
    timings["cart_forest"] = time.time() - t0
    m = score("CART forest (src.tree)", mine.predict_proba(Xva), mine.predict_proba(Xte),
              timings["cart_forest"])
    m["oob_score"] = mine.oob_score_

    t0 = time.time()
    hw1 = HW1RandomForest(n_estimators=args.trees, max_features=args.mf1,
                          random_state=args.seed,
                          feature_names=FEATURE_NAMES).fit(Xtr, ytr)
    timings["hw1_forest"] = time.time() - t0
    m = score("HW1 forest (ID3+median)", hw1.predict_proba(Xva), hw1.predict_proba(Xte),
              timings["hw1_forest"])
    m["oob_score"] = hw1.oob_score_

    # --- neural networks on character n-grams -------------------------------
    vec = CharNgramVectorizer(ngram_range=(2, 4), max_features=args.vocab, min_df=3)
    Ntr = vec.fit_transform(txt_tr)
    Nva = vec.transform([str(s) for s in d["val"]["text"]])
    Nte = vec.transform([str(s) for s in d["test"]["text"]])

    t0 = time.time()
    mynn = NeuralNet(hidden=tuple(args.hidden), epochs=args.epochs, patience=4,
                     random_state=args.seed, verbose=False).fit(Ntr, ytr, Nva, yva)
    timings["adam_nn"] = time.time() - t0
    score("Adam net (src.nn)", mynn.predict_proba(Nva), mynn.predict_proba(Nte),
          timings["adam_nn"])

    del mynn
    t0 = time.time()
    hw3 = HW3NeuralNetwork(hidden=tuple(args.hidden), learning_rate=args.lr3,
                           epochs=args.epochs, batch_size=args.batch,
                           l2_alpha=args.l2, patience=4, seed=args.seed,
                           verbose=False).fit(Ntr, ytr, Nva, yva)
    timings["hw3_nn"] = time.time() - t0
    m = score("HW3 net (layers+SGD)", hw3.predict_proba(Nva), hw3.predict_proba(Nte),
              timings["hw3_nn"])
    m["epochs_run"] = len(hw3.history_["train_loss"])

    # --- do HW1's metrics agree with src.evaluate? --------------------------
    pred = (hw1.predict_proba(Xte) >= results["HW1 forest (ID3+median)"]["threshold"]
            ).astype(int)
    hw_m = hw1_metrics(yte, pred)
    mine_m = metrics(yte, pred)
    agree = all(abs(hw_m[k] - mine_m[k]) < 1e-9
                for k in ("accuracy", "precision", "recall", "f1"))
    cm = hw_m["confusion_matrix"]
    print(f"\n  HW1 metrics vs src.evaluate: "
          f"{'AGREE to 1e-9' if agree else 'DISAGREE'}  "
          f"(HW1 confusion [[TN={cm[0,0]}, FP={cm[0,1]}], "
          f"[FN={cm[1,0]}, TP={cm[1,1]}]])")

    return results, {"metrics_agree": bool(agree),
                     "hw3_history": hw3.history_,
                     "n_train": int(n_sub)}


def plot(all_res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True,
                         "grid.alpha": .3, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.autolayout": True})
    pairs = [("HW2 logreg", "sklearn logreg", "logistic regression"),
             ("HW1 forest (ID3+median)", "CART forest (src.tree)", "random forest"),
             ("HW3 net (layers+SGD)", "Adam net (src.nn)", "neural net")]
    tracks = [t for t in TRACKS if t in all_res]
    fig, axes = plt.subplots(1, len(tracks), figsize=(3.6 * len(tracks), 3.6), sharey=True)
    if len(tracks) == 1:
        axes = [axes]
    for ax, t in zip(axes, tracks):
        labels = [p[2] for p in pairs]
        hw = [all_res[t][p[0]]["f1"] * 100 for p in pairs]
        sv = [all_res[t][p[1]]["f1"] * 100 for p in pairs]
        x = np.arange(len(pairs))
        b1 = ax.bar(x - .2, hw, .4, label="from homework code", color="#2a9d8f")
        b2 = ax.bar(x + .2, sv, .4, label="standalone (src/)", color="#6a3d9a")
        ax.bar_label(b1, fmt="%.0f", fontsize=7, padding=1)
        ax.bar_label(b2, fmt="%.0f", fontsize=7, padding=1)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=8)
        ax.set_title(f"{t} track")
        ax.set_ylim(0, 112)
    axes[0].set_ylabel("test F1, phishing class (%)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Homework-derived models vs the standalone implementations", fontsize=10)
    fig.savefig(FIG / "homework_vs_standalone.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", nargs="+", default=list(TRACKS))
    ap.add_argument("--subsample", type=int, default=60000)
    ap.add_argument("--trees", type=int, default=60)
    ap.add_argument("--mf1", type=float, default=0.25,
                    help="feature fraction per HW1 tree (tuned on validation)")
    ap.add_argument("--vocab", type=int, default=3000)
    ap.add_argument("--hidden", nargs="+", type=int, default=[256, 64])
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr2", type=float, default=0.5)
    ap.add_argument("--iter2", type=int, default=3000)
    ap.add_argument("--lr3", type=float, default=0.5)
    ap.add_argument("--l2", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=349)
    args = ap.parse_args()

    for hw in (1, 2, 3):
        if not available(hw):
            sys.exit(f"homework {hw} repo not found; expected at src.homework.HW_DIRS[{hw}]")

    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    out_json = TAB / "homework_models.json"

    # Each track is run in its own process. Holding three tracks' arrays and
    # models at once needs more commit charge than this machine has free, and
    # a fresh process is the simplest way to hand the memory back.
    if len(args.tracks) > 1:
        import subprocess
        passthrough = []
        for k, v in vars(args).items():
            if k in ("tracks",):
                continue
            flag = "--" + k.replace("_", "-")
            passthrough += ([flag] + [str(x) for x in v]) if isinstance(v, list)                 else [flag, str(v)]
        for t in args.tracks:
            r = subprocess.run([sys.executable, str(Path(__file__).resolve()),
                                "--tracks", t, *passthrough])
            if r.returncode != 0:
                return r.returncode
        blob = json.loads(out_json.read_text())
        write_outputs(blob["results"], blob["extra"], args)
        return 0

    all_res, extra = {}, {}
    if out_json.exists():            # merge with tracks already finished
        prev = json.loads(out_json.read_text())
        all_res.update(prev.get("results", {}))
        extra.update(prev.get("extra", {}))
    for t in args.tracks:
        all_res[t], extra[t] = run_track(t, args)

    with open(out_json, "w") as f:
        json.dump({"results": all_res, "extra": extra, "config": vars(args)},
                  f, indent=2, default=float)

    write_outputs(all_res, extra, args)
    return 0


def write_outputs(all_res, extra, args):
    ordered = {t: all_res[t] for t in TRACKS if t in all_res}
    lines = []
    for t, res in ordered.items():
        lines += [f"\nTRACK {t}  (train n={extra[t]['n_train']:,})", HEADER,
                  "-" * len(HEADER)]
        lines += [format_row(k, m) for k, m in res.items()]
        lines.append(f"  HW1 metrics agree with src.evaluate: {extra[t]['metrics_agree']}")
    (TAB / "homework_models.txt").write_text("\n".join(lines), encoding="utf-8")
    plot(all_res)
    print(f"\nsaved -> {TAB/'homework_models.txt'}")
    print(f"figure -> {FIG/'homework_vs_standalone.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
