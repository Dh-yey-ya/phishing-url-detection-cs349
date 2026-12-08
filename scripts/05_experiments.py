"""Bias/variance, learning curves, ROC curves and feature importance figures."""
import argparse, json, sys, time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluate import best_f1_threshold, metrics, roc_curve     # noqa: E402
from src.features import FEATURE_NAMES                             # noqa: E402
from src.ngrams import CharNgramVectorizer                         # noqa: E402
from src.nn import NeuralNet                                       # noqa: E402
from src.pipeline import load_track                                # noqa: E402
from src.tree import DecisionTree, RandomForest                    # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "figures"
TAB = ROOT / "results" / "tables"

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 130, "font.size": 9,
    "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
    "axes.spines.right": False, "figure.autolayout": True,
})
C = {"train": "#1f77b4", "val": "#d62728", "test": "#2ca02c",
     "forest": "#6a3d9a", "nn": "#e6550d", "tree": "#1f77b4"}


def depth_experiment(d, depths, n_sub, seed=349):
    """Bias/variance as tree depth grows: train F1 rises, val F1 turns over."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(d["train"]["y"]), min(n_sub, len(d["train"]["y"])), replace=False)
    X, y = d["train"]["X"][idx], d["train"]["y"][idx]
    Xv, yv = d["val"]["X"], d["val"]["y"]
    rows = []
    for dep in depths:
        t0 = time.time()
        t = DecisionTree(max_depth=dep, min_samples_leaf=5, random_state=seed).fit(X, y)
        rows.append({
            "depth": dep,
            "train_f1": metrics(y, t.predict(X))["f1"],
            "val_f1": metrics(yv, t.predict(Xv))["f1"],
            "train_acc": metrics(y, t.predict(X))["accuracy"],
            "val_acc": metrics(yv, t.predict(Xv))["accuracy"],
            "leaves": t.n_leaves(), "fit_s": time.time() - t0,
        })
        print(f"    depth={dep:3d} leaves={rows[-1]['leaves']:6d} "
              f"train_f1={rows[-1]['train_f1']:.3f} val_f1={rows[-1]['val_f1']:.3f}", flush=True)
    return rows


def ntrees_experiment(d, n_list, max_depth, n_sub, seed=349):
    """Variance reduction: validation score vs ensemble size."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(d["train"]["y"]), min(n_sub, len(d["train"]["y"])), replace=False)
    X, y = d["train"]["X"][idx], d["train"]["y"][idx]
    Xv, yv = d["val"]["X"], d["val"]["y"]
    rf = RandomForest(n_estimators=max(n_list), max_depth=max_depth,
                      min_samples_leaf=2, max_features="sqrt",
                      random_state=seed).fit(X, y)
    # evaluate prefixes of the same forest so the curve is monotone in effort
    rows, acc = [], np.zeros(len(yv))
    probs = [t.predict_proba(Xv) for t in rf.trees]
    for i, p in enumerate(probs, start=1):
        acc += p
        if i in n_list:
            s = acc / i
            m = metrics(yv, (s >= 0.5).astype(int), s)
            rows.append({"n_trees": i, "val_f1": m["f1"], "val_auc": m["roc_auc"],
                         "val_acc": m["accuracy"]})
            print(f"    trees={i:4d} val_f1={m['f1']:.4f} val_auc={m['roc_auc']:.4f}", flush=True)
    return rows


def learning_curve(d, sizes, n_trees, max_depth, seed=349):
    """Test F1 as the training set grows, for the forest and the char-n-gram net."""
    rng = np.random.default_rng(seed)
    ytr_all = d["train"]["y"]
    Xte, yte = d["test"]["X"], d["test"]["y"]
    Xva, yva = d["val"]["X"], d["val"]["y"]
    rows = []
    for n in sizes:
        n = min(n, len(ytr_all))
        idx = rng.choice(len(ytr_all), n, replace=False)

        rf = RandomForest(n_estimators=n_trees, max_depth=max_depth, min_samples_leaf=2,
                          max_features="sqrt", random_state=seed
                          ).fit(d["train"]["X"][idx], ytr_all[idx])
        thr, _ = best_f1_threshold(yva, rf.predict_proba(Xva))
        sf = rf.predict_proba(Xte)
        mf = metrics(yte, (sf >= thr).astype(int), sf)

        vec = CharNgramVectorizer(ngram_range=(2, 4), max_features=3000, min_df=2)
        Tr = vec.fit_transform([str(s) for s in d["train"]["text"][idx]])
        Va = vec.transform([str(s) for s in d["val"]["text"]])
        Te = vec.transform([str(s) for s in d["test"]["text"]])
        nn = NeuralNet(hidden=(256, 64), epochs=20, patience=3,
                       random_state=seed, verbose=False).fit(Tr, ytr_all[idx], Va, yva)
        thr_n, _ = best_f1_threshold(yva, nn.predict_proba(Va))
        sn = nn.predict_proba(Te)
        mn = metrics(yte, (sn >= thr_n).astype(int), sn)

        rows.append({"n": n, "forest_f1": mf["f1"], "forest_auc": mf["roc_auc"],
                     "nn_f1": mn["f1"], "nn_auc": mn["roc_auc"]})
        print(f"    n={n:6d}  forest F1={mf['f1']:.4f}/AUC={mf['roc_auc']:.4f}   "
              f"charnn F1={mn['f1']:.4f}/AUC={mn['roc_auc']:.4f}", flush=True)
    return rows


# ---------------------------------------------------------------- plotting ---
def plot_depth(rows, track):
    f, ax = plt.subplots(figsize=(5.4, 3.6))
    dd = [r["depth"] for r in rows]
    ax.plot(dd, [r["train_f1"] for r in rows], "o-", color=C["train"], label="train F1")
    ax.plot(dd, [r["val_f1"] for r in rows], "s-", color=C["val"], label="validation F1")
    best = max(rows, key=lambda r: r["val_f1"])
    ax.axvline(best["depth"], ls=":", c="gray")
    ax.annotate(f"best depth={best['depth']}", (best["depth"], best["val_f1"]),
                textcoords="offset points", xytext=(6, -14), fontsize=8, color="gray")
    ax.set_xlabel("max tree depth"); ax.set_ylabel("F1 (phishing class)")
    ax.set_title(f"Bias/variance vs tree depth — {track} track")
    ax.legend(frameon=False)
    f.savefig(FIG / f"depth_bias_variance_{track}.png"); plt.close(f)


def plot_ntrees(rows, track):
    f, ax = plt.subplots(figsize=(5.4, 3.6))
    n = [r["n_trees"] for r in rows]
    ax.plot(n, [r["val_f1"] for r in rows], "o-", color=C["forest"], label="validation F1")
    ax.plot(n, [r["val_auc"] for r in rows], "^-", color=C["test"], label="validation ROC-AUC")
    ax.set_xscale("log"); ax.set_xlabel("number of trees in the forest")
    ax.set_ylabel("score"); ax.set_title(f"Variance reduction vs ensemble size — {track} track")
    ax.legend(frameon=False)
    f.savefig(FIG / f"ntrees_{track}.png"); plt.close(f)


def plot_learning(rows, track):
    f, ax = plt.subplots(figsize=(5.4, 3.6))
    n = [r["n"] for r in rows]
    ax.plot(n, [r["forest_f1"] for r in rows], "o-", color=C["forest"],
            label="random forest (hand features)")
    ax.plot(n, [r["nn_f1"] for r in rows], "s-", color=C["nn"],
            label="neural net (char n-grams)")
    ax.set_xscale("log"); ax.set_xlabel("training examples")
    ax.set_ylabel("test F1 (phishing class)")
    ax.set_title(f"Learning curves — {track} track")
    ax.legend(frameon=False)
    f.savefig(FIG / f"learning_curve_{track}.png"); plt.close(f)


def plot_importance(track):
    j = json.loads((TAB / "feature_models.json").read_text())
    imp = j["importances"][track][:15][::-1]
    f, ax = plt.subplots(figsize=(5.4, 4.2))
    ax.barh([k for k, _ in imp], [v for _, v in imp], color=C["forest"])
    ax.set_xlabel("mean impurity decrease (normalised)")
    ax.set_title(f"Top features, from-scratch forest — {track} track")
    f.savefig(FIG / f"feature_importance_{track}.png"); plt.close(f)


def plot_track_summary():
    jf = json.loads((TAB / "feature_models.json").read_text())["results"]
    jn = json.loads((TAB / "charnn_models.json").read_text())["results"]
    tracks = ["raw", "normalized", "hard"]
    series = {
        "one-rule (no ML)": [jf[t]["one-rule"]["f1"] * 100 for t in tracks],
        "logistic regression": [jf[t]["logreg @tuned"]["f1"] * 100 for t in tracks],
        "random forest (mine)": [jf[t]["my_forest @tuned"]["f1"] * 100 for t in tracks],
        "char-n-gram net (mine)": [jn[t]["charnn @tuned"]["f1"] * 100 for t in tracks],
    }
    f, ax = plt.subplots(figsize=(6.4, 3.8))
    x = np.arange(len(tracks)); w = 0.2
    cols = ["#999999", "#1f77b4", C["forest"], C["nn"]]
    for i, (k, v) in enumerate(series.items()):
        b = ax.bar(x + (i - 1.5) * w, v, w, label=k, color=cols[i])
        ax.bar_label(b, fmt="%.0f", fontsize=7, padding=1)
    ax.set_xticks(x)
    ax.set_xticklabels(["raw\n(as published)", "normalized\n(scheme+www stripped)",
                        "hard\n(bare hostnames)"])
    ax.set_ylabel("test F1, phishing class (%)"); ax.set_ylim(0, 112)
    ax.set_title("Removing collection artifacts changes the whole picture")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    f.savefig(FIG / "track_summary.png"); plt.close(f)


def plot_roc(track):
    import pickle
    d = load_track(track)
    yte, Xte = d["test"]["y"], d["test"]["X"]
    f, ax = plt.subplots(figsize=(4.8, 4.4))
    with open(ROOT / "models" / f"features_{track}.pkl", "rb") as fh:
        rf = pickle.load(fh)["models"]["my_forest"]
    s = rf.predict_proba(Xte)
    fpr, tpr = roc_curve(yte, s)
    ax.plot(fpr, tpr, color=C["forest"],
            label=f"random forest (AUC={metrics(yte,(s>=.5).astype(int),s)['roc_auc']:.3f})")
    with open(ROOT / "models" / f"charnn_{track}.pkl", "rb") as fh:
        o = pickle.load(fh)
    sn = o["nn"].predict_proba(o["vectorizer"].transform([str(x) for x in d["test"]["text"]]))
    fpr2, tpr2 = roc_curve(yte, sn)
    ax.plot(fpr2, tpr2, color=C["nn"],
            label=f"char n-gram net (AUC={metrics(yte,(sn>=.5).astype(int),sn)['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k:", lw=1, label="chance")
    ax.set_xlabel("false positive rate"); ax.set_ylabel("true positive rate (recall)")
    ax.set_title(f"ROC — {track} track"); ax.legend(frameon=False, fontsize=8, loc="lower right")
    f.savefig(FIG / f"roc_{track}.png"); plt.close(f)


def plot_nn_history():
    h = json.loads((TAB / "charnn_models.json").read_text())["history"]
    f, axes = plt.subplots(1, 3, figsize=(10, 3.1), sharey=False)
    for ax, t in zip(axes, ["raw", "normalized", "hard"]):
        ax.plot(range(1, len(h[t]["train_loss"]) + 1), h[t]["train_loss"],
                "o-", color=C["train"], label="train loss")
        ax.plot(range(1, len(h[t]["val_loss"]) + 1), h[t]["val_loss"],
                "s-", color=C["val"], label="val loss")
        ax.set_title(t); ax.set_xlabel("epoch")
    axes[0].set_ylabel("binary cross-entropy"); axes[0].legend(frameon=False, fontsize=8)
    f.suptitle("Neural network overfits quickly once artifacts are removed", fontsize=10)
    f.savefig(FIG / "nn_training_curves.png"); plt.close(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", default="hard")
    ap.add_argument("--n-sub", type=int, default=40000)
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)

    d = load_track(args.track)
    out = {}
    print(f"\n[1/3] depth sweep ({args.track})")
    out["depth"] = depth_experiment(d, [2, 4, 6, 8, 10, 12, 16, 20, 24, 30], args.n_sub)
    print(f"\n[2/3] ensemble size sweep ({args.track})")
    out["ntrees"] = ntrees_experiment(d, [1, 2, 5, 10, 25, 50, 100, 200], 18, args.n_sub)
    print(f"\n[3/3] learning curves ({args.track})")
    out["learning"] = learning_curve(d, [2000, 5000, 10000, 25000, 50000, 100000], 60, 18)

    with open(TAB / f"experiments_{args.track}.json", "w") as f:
        json.dump(out, f, indent=2, default=float)

    plot_depth(out["depth"], args.track)
    plot_ntrees(out["ntrees"], args.track)
    plot_learning(out["learning"], args.track)
    plot_importance(args.track)
    for t in ("raw", "normalized", "hard"):
        plot_roc(t)
    plot_track_summary()
    plot_nn_history()
    print(f"\nfigures -> {FIG}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
