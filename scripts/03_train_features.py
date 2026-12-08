"""Train the hand-crafted-feature models on every track and report test metrics.

Models
  majority          predict the majority class (floor)
  one-rule          "not https://www." => phishing   (the collection artifact)
  logreg            logistic regression on 40 standardised lexical features
  my_tree           Homework 1 decision tree (from scratch), depth tuned on val
  my_forest         from-scratch random forest (bootstrap + sqrt feature subsets)
  sklearn_forest    scikit-learn RandomForestClassifier, as a correctness check
"""
import argparse, json, pickle, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sklearn.ensemble import RandomForestClassifier          # noqa: E402
from sklearn.linear_model import LogisticRegression          # noqa: E402

from src.data import TRACKS                                   # noqa: E402
from src.evaluate import (HEADER, best_f1_threshold, format_row,  # noqa: E402
                          metrics, threshold_for_recall)
from src.features import FEATURE_NAMES                        # noqa: E402
from src.pipeline import load_track, standardize              # noqa: E402
from src.tree import DecisionTree, RandomForest               # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "results" / "tables"
MODELS = ROOT / "models"


def run_track(track, n_trees, max_depth, subsample, seed=349):
    d = load_track(track)
    ytr, yva, yte = d["train"]["y"], d["val"]["y"], d["test"]["y"]
    Xtr, Xva, Xte = d["train"]["X"], d["val"]["X"], d["test"]["X"]

    if subsample and subsample < len(ytr):
        idx = np.random.default_rng(seed).choice(len(ytr), subsample, replace=False)
        Xtr_s, ytr_s = Xtr[idx], ytr[idx]
    else:
        Xtr_s, ytr_s = Xtr, ytr

    (Str, Sva, Ste), _ = standardize(Xtr, Xva, Xte)
    results, fitted, scored = {}, {}, {}

    # --- floors (no probability, no tuning) ---------------------------------
    maj = int(ytr.mean() >= 0.5)
    results["majority"] = metrics(yte, np.full(len(yte), maj),
                                  np.full(len(yte), float(maj)))
    rule = (~np.char.startswith(d["test"]["text"].astype(str), "https://www.")).astype(int)
    results["one-rule"] = metrics(yte, rule, rule.astype(float))

    # --- logistic regression ------------------------------------------------
    t0 = time.time()
    lr = LogisticRegression(max_iter=2000, C=1.0).fit(Str, ytr)
    scored["logreg"] = (lr.predict_proba(Sva)[:, 1], lr.predict_proba(Ste)[:, 1],
                        time.time() - t0)
    fitted["logreg"] = lr

    # --- my decision tree: depth tuned on validation ------------------------
    best, depth_curve = (-1.0, None, None), []
    for dep in (2, 4, 6, 8, 10, 12, 16, 20, 24, 28, 32):
        t0 = time.time()
        t = DecisionTree(max_depth=dep, min_samples_leaf=5,
                         random_state=seed).fit(Xtr_s, ytr_s)
        tr = metrics(ytr_s, t.predict(Xtr_s))
        va = metrics(yva, t.predict(Xva), t.predict_proba(Xva))
        depth_curve.append({"depth": dep, "train_f1": tr["f1"], "train_acc": tr["accuracy"],
                            "val_f1": va["f1"], "val_acc": va["accuracy"],
                            "val_auc": va["roc_auc"], "leaves": t.n_leaves(),
                            "fit_s": time.time() - t0})
        if va["f1"] > best[0]:
            best = (va["f1"], dep, t)
    tree = best[2]
    scored["my_tree"] = (tree.predict_proba(Xva), tree.predict_proba(Xte), None)
    fitted["my_tree"] = tree

    # --- my random forest ---------------------------------------------------
    t0 = time.time()
    rf = RandomForest(n_estimators=n_trees, max_depth=max_depth, min_samples_leaf=2,
                      max_features="sqrt", random_state=seed).fit(Xtr_s, ytr_s)
    scored["my_forest"] = (rf.predict_proba(Xva), rf.predict_proba(Xte), time.time() - t0)
    fitted["my_forest"] = rf

    # --- scikit-learn forest (correctness check) ----------------------------
    t0 = time.time()
    sk = RandomForestClassifier(n_estimators=n_trees, max_depth=max_depth,
                                min_samples_leaf=2, max_features="sqrt",
                                n_jobs=-1, random_state=seed).fit(Xtr_s, ytr_s)
    scored["sklearn_forest"] = (sk.predict_proba(Xva)[:, 1],
                                sk.predict_proba(Xte)[:, 1], time.time() - t0)
    fitted["sklearn_forest"] = sk

    # --- score every model at 0.5 and at a validation-tuned threshold -------
    thresholds = {}
    for name, (sv, st, fit_s) in scored.items():
        results[name] = metrics(yte, (st >= 0.5).astype(int), st)
        thr, _ = best_f1_threshold(yva, sv)
        thresholds[name] = thr
        tuned = metrics(yte, (st >= thr).astype(int), st)
        tuned["threshold"] = thr
        results[name + " @tuned"] = tuned
        if fit_s is not None:
            results[name]["fit_s"] = fit_s
    results["my_tree"]["best_depth"] = best[1]
    results["my_forest"]["oob_score"] = rf.oob_score_
    # a high-recall operating point for the best ranker, as a security system
    # would actually be deployed
    thr95 = threshold_for_recall(yva, scored["my_forest"][0], 0.95)
    r95 = metrics(yte, (scored["my_forest"][1] >= thr95).astype(int), scored["my_forest"][1])
    r95["threshold"] = thr95
    results["my_forest @recall95"] = r95

    imp = sorted(zip(FEATURE_NAMES, rf.feature_importances_),
                 key=lambda kv: -kv[1])
    return results, fitted, imp, depth_curve, len(ytr_s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", nargs="+", default=list(TRACKS))
    ap.add_argument("--n-trees", type=int, default=150)
    ap.add_argument("--max-depth", type=int, default=18)
    ap.add_argument("--subsample", type=int, default=0,
                    help="0 = use the full training split")
    args = ap.parse_args()

    TAB.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    all_res, all_imp, all_curves, lines = {}, {}, {}, []

    for track in args.tracks:
        print(f"\n{'='*92}\nTRACK: {track}\n{'='*92}", flush=True)
        res, fitted, imp, curve, n_used = run_track(
            track, args.n_trees, args.max_depth, args.subsample)
        all_res[track], all_imp[track], all_curves[track] = res, imp, curve

        head = f"\nTRACK {track}  (train n={n_used:,}, {args.n_trees} trees, max_depth={args.max_depth})"
        print(head); print(HEADER); print("-" * len(HEADER))
        lines += [head, HEADER, "-" * len(HEADER)]
        for name, m in res.items():
            row = format_row(name, m)
            print(row); lines.append(row)

        oob = res["my_forest"].get("oob_score")
        extra = (f"  my_forest OOB accuracy = {oob:.4f} | "
                 f"my_tree best depth = {res['my_tree']['best_depth']} | "
                 f"fit: mine {res['my_forest']['fit_s']:.1f}s vs "
                 f"sklearn {res['sklearn_forest']['fit_s']:.1f}s")
        print(extra); lines.append(extra)

        print("\n  top 12 features (my_forest):")
        lines.append("\n  top 12 features (my_forest):")
        for n, v in imp[:12]:
            s = f"    {n:<24s} {v:.4f}"
            print(s); lines.append(s)

        with open(MODELS / f"features_{track}.pkl", "wb") as f:
            pickle.dump({"models": fitted, "feature_names": FEATURE_NAMES}, f)

    (TAB / "feature_models.txt").write_text("\n".join(lines), encoding="utf-8")
    with open(TAB / "feature_models.json", "w") as f:
        json.dump({"results": all_res,
                   "importances": {k: [(n, float(v)) for n, v in u]
                                   for k, u in all_imp.items()},
                   "depth_curves": all_curves}, f, indent=2, default=float)
    print(f"\nsaved -> {TAB/'feature_models.txt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
