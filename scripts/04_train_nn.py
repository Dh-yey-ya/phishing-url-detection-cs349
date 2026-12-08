"""Train the from-scratch neural network on character n-grams (no hand features).

This is the 'learned representation' arm of the comparison: the network sees
only raw characters, so anything it finds it had to discover for itself.
"""
import argparse, json, pickle, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import TRACKS                                        # noqa: E402
from src.evaluate import (HEADER, best_f1_threshold, format_row,   # noqa: E402
                          metrics, threshold_for_recall)
from src.ngrams import CharNgramVectorizer                         # noqa: E402
from src.nn import NeuralNet                                       # noqa: E402
from src.pipeline import load_track                                # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "results" / "tables"
MODELS = ROOT / "models"


def run_track(track, args):
    d = load_track(track)
    tr, va, te = d["train"], d["val"], d["test"]

    if args.subsample and args.subsample < len(tr["y"]):
        idx = np.random.default_rng(349).choice(len(tr["y"]), args.subsample, replace=False)
        tr_text, ytr = tr["text"][idx], tr["y"][idx]
    else:
        tr_text, ytr = tr["text"], tr["y"]

    t0 = time.time()
    vec = CharNgramVectorizer(ngram_range=tuple(args.ngrams),
                              max_features=args.max_features, min_df=3)
    Xtr = vec.fit_transform([str(s) for s in tr_text])
    Xva = vec.transform([str(s) for s in va["text"]])
    Xte = vec.transform([str(s) for s in te["text"]])
    vec_s = time.time() - t0
    print(f"  vectorised {Xtr.shape} vocab={len(vec.vocabulary_)} "
          f"density={Xtr.nnz/(Xtr.shape[0]*Xtr.shape[1]):.4f} in {vec_s:.1f}s", flush=True)

    t0 = time.time()
    nn = NeuralNet(hidden=tuple(args.hidden), lr=args.lr, epochs=args.epochs,
                   batch_size=args.batch_size, l2=args.l2, patience=4,
                   class_weight="balanced" if args.balanced else None,
                   random_state=349, verbose=True)
    nn.fit(Xtr, ytr, X_val=Xva, y_val=va["y"])
    fit_s = time.time() - t0

    sv, st = nn.predict_proba(Xva), nn.predict_proba(Xte)
    out = {}
    out["charnn"] = metrics(te["y"], (st >= 0.5).astype(int), st)
    out["charnn"]["fit_s"] = fit_s
    out["charnn"]["vec_s"] = vec_s
    thr, _ = best_f1_threshold(va["y"], sv)
    out["charnn @tuned"] = metrics(te["y"], (st >= thr).astype(int), st)
    out["charnn @tuned"]["threshold"] = thr
    thr95 = threshold_for_recall(va["y"], sv, 0.95)
    out["charnn @recall95"] = metrics(te["y"], (st >= thr95).astype(int), st)
    out["charnn @recall95"]["threshold"] = thr95

    with open(MODELS / f"charnn_{track}.pkl", "wb") as f:
        pickle.dump({"vectorizer": vec, "nn": nn, "threshold": thr}, f)
    return out, nn.history_, len(ytr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", nargs="+", default=list(TRACKS))
    ap.add_argument("--ngrams", nargs=2, type=int, default=[2, 4])
    ap.add_argument("--max-features", type=int, default=3000)
    ap.add_argument("--hidden", nargs="+", type=int, default=[256, 64])
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--l2", type=float, default=1e-5)
    ap.add_argument("--subsample", type=int, default=60000)
    ap.add_argument("--balanced", action="store_true")
    args = ap.parse_args()

    TAB.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    all_res, all_hist, lines = {}, {}, []

    for track in args.tracks:
        print(f"\n{'='*92}\nTRACK: {track}  (char n-grams {tuple(args.ngrams)}, "
              f"hidden={tuple(args.hidden)})\n{'='*92}", flush=True)
        res, hist, n_used = run_track(track, args)
        all_res[track], all_hist[track] = res, hist
        head = f"\nTRACK {track}  (train n={n_used:,})"
        print(head); print(HEADER); print("-" * len(HEADER))
        lines += [head, HEADER, "-" * len(HEADER)]
        for k, m in res.items():
            row = format_row(k, m)
            print(row); lines.append(row)

    (TAB / "charnn_models.txt").write_text("\n".join(lines), encoding="utf-8")
    with open(TAB / "charnn_models.json", "w") as f:
        json.dump({"results": all_res, "history": all_hist}, f, indent=2, default=float)
    print(f"\nsaved -> {TAB/'charnn_models.txt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
