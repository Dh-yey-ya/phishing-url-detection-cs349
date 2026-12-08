"""Compact, dependency-light model bundle for the web demo and AWS deployment.

The training pickles hold Python objects (one per tree node) and run to tens of
megabytes. For serving, each tree is flattened into flat NumPy arrays and the
network keeps only its weights, which makes the deployed artifact a few MB and
removes any dependency on scikit-learn at inference time.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np

from src.features import FEATURE_NAMES, extract_features, split_url

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
BUNDLE = MODELS / "serving.npz"
META = MODELS / "serving_meta.json"


# --------------------------------------------------------------- export ------
def _flatten_forest(forest, max_trees=None):
    feat, thr, left, right, proba, offsets = [], [], [], [], [], []
    trees = forest.trees[:max_trees] if max_trees else forest.trees
    for t in trees:
        offsets.append(len(feat))
        stack = [t.root]
        ids = {id(t.root): len(feat)}
        # pre-allocate node slots in DFS order
        order = []
        while stack:
            nd = stack.pop()
            order.append(nd)
            if not nd.is_leaf:
                stack.append(nd.left)
                stack.append(nd.right)
        base = len(feat)
        index = {id(nd): base + i for i, nd in enumerate(order)}
        for nd in order:
            if nd.is_leaf:
                feat.append(-1); thr.append(0.0)
                left.append(-1); right.append(-1)
                proba.append(nd.proba)
            else:
                feat.append(nd.feature); thr.append(nd.threshold)
                left.append(index[id(nd.left)]); right.append(index[id(nd.right)])
                proba.append(nd.proba)
    return (np.asarray(feat, np.int16), np.asarray(thr, np.float32),
            np.asarray(left, np.int32), np.asarray(right, np.int32),
            np.asarray(proba, np.float32), np.asarray(offsets, np.int32))


def _thr_at_fpr(y, scores, target):
    """Threshold whose false-positive rate on legitimate sites is ~`target`."""
    neg = np.sort(scores[y == 0])[::-1]
    k = int(np.floor(target * len(neg)))
    return float(neg[min(k, len(neg) - 1)])


def export(track="hard", max_trees=80):
    """Flatten the trained models and calibrate decision thresholds.

    Thresholds that maximise F1 sit very low (~0.12) because the phishing class
    is the minority, and at that cut the demo would flag ordinary sites. The
    bundle therefore also stores thresholds calibrated to fixed false-positive
    rates on the validation split, and the demo uses the 5% one.
    """
    from src.evaluate import best_f1_threshold, metrics
    from src.pipeline import load_track

    with open(MODELS / f"features_{track}.pkl", "rb") as f:
        rf = pickle.load(f)["models"]["my_forest"]
    with open(MODELS / f"charnn_{track}.pkl", "rb") as f:
        o = pickle.load(f)
    vec, nn = o["vectorizer"], o["nn"]

    print("calibrating thresholds on the validation split ...", flush=True)
    d = load_track(track)
    yv, yt = d["val"]["y"], d["test"]["y"]
    sv_rf, st_rf = rf.predict_proba(d["val"]["X"]), rf.predict_proba(d["test"]["X"])
    Vv = vec.transform([str(x) for x in d["val"]["text"]])
    Vt = vec.transform([str(x) for x in d["test"]["text"]])
    sv_nn, st_nn = nn.predict_proba(Vv), nn.predict_proba(Vt)
    sv_en, st_en = (sv_rf + sv_nn) / 2.0, (st_rf + st_nn) / 2.0

    thresholds, test_metrics = {}, {}
    for name, sv, st in (("forest", sv_rf, st_rf), ("charnn", sv_nn, st_nn),
                         ("ensemble", sv_en, st_en)):
        f1_thr, _ = best_f1_threshold(yv, sv)
        thresholds[name] = {
            "f1": f1_thr,
            "fpr01": _thr_at_fpr(yv, sv, 0.01),
            "fpr05": _thr_at_fpr(yv, sv, 0.05),
            "fpr10": _thr_at_fpr(yv, sv, 0.10),
        }
        test_metrics[name] = {
            "at_f1": metrics(yt, (st >= f1_thr).astype(int), st),
            "at_fpr05": metrics(yt, (st >= thresholds[name]["fpr05"]).astype(int), st),
        }

    feat, thr, left, right, proba, offs = _flatten_forest(rf, max_trees)
    payload = {
        "rf_feat": feat, "rf_thr": thr, "rf_left": left, "rf_right": right,
        "rf_proba": proba, "rf_offsets": offs,
        "nn_idf": vec.idf_.astype(np.float32),
    }
    for i, (W, b) in enumerate(zip(nn.W, nn.b)):
        payload[f"nn_W{i}"] = W.astype(np.float32)
        payload[f"nn_b{i}"] = b.astype(np.float32)
    np.savez_compressed(BUNDLE, **payload)

    META.write_text(json.dumps({
        "track": track,
        "n_trees": int(len(offs)),
        "n_layers": len(nn.W),
        "vocabulary": vec.vocabulary_,
        "ngram_range": list(vec.ngram_range),
        "sublinear_tf": vec.sublinear_tf,
        "feature_names": FEATURE_NAMES,
        "thresholds": thresholds,
        "test_metrics": test_metrics,
    }, indent=1), encoding="utf-8")
    size = BUNDLE.stat().st_size / 1e6
    print(f"exported {len(offs)} trees + {len(nn.W)}-layer net -> {BUNDLE} ({size:.1f} MB)")
    for k, v in thresholds.items():
        m = test_metrics[k]["at_fpr05"]
        print(f"  {k:<9s} @fpr5% thr={v['fpr05']:.3f}  "
              f"precision={m['precision']*100:.1f}%  recall={m['recall']*100:.1f}%  "
              f"AUC={m['roc_auc']*100:.1f}%")
    return BUNDLE


# -------------------------------------------------------------- predict ------
class Predictor:
    """Scores a URL with both models. No scikit-learn needed."""

    def __init__(self, bundle=BUNDLE, meta=META):
        z = np.load(bundle)
        self.rf = {k[3:]: z[k] for k in z.files if k.startswith("rf_")}
        self.W = [z[f"nn_W{i}"] for i in range(len([k for k in z.files
                                                    if k.startswith("nn_W")]))]
        self.b = [z[f"nn_b{i}"] for i in range(len(self.W))]
        self.idf = z["nn_idf"]
        m = json.loads(Path(meta).read_text(encoding="utf-8"))
        self.meta = m
        self.vocab = m["vocabulary"]
        self.ngram_range = tuple(m["ngram_range"])
        self.sublinear_tf = m["sublinear_tf"]
        self.thresholds = m["thresholds"]
        self.operating_point = "fpr05"

    # the hard-track models judge a HOSTNAME
    @staticmethod
    def hostname(url: str) -> str:
        p = split_url(url if "://" in url else "http://" + url.lstrip("/"))
        h = p["host"]
        return h[4:] if h.startswith("www.") else h

    def _forest_proba(self, x):
        feat, thr = self.rf["feat"], self.rf["thr"]
        left, right, proba = self.rf["left"], self.rf["right"], self.rf["proba"]
        total = 0.0
        for start in self.rf["offsets"]:
            i = int(start)
            while feat[i] >= 0:
                i = int(left[i]) if x[feat[i]] <= thr[i] else int(right[i])
            total += float(proba[i])
        return total / len(self.rf["offsets"])

    def _ngram_vector(self, text):
        s = f"^{text.lower()}$"
        lo, hi = self.ngram_range
        counts = {}
        for n in range(lo, hi + 1):
            for i in range(len(s) - n + 1):
                j = self.vocab.get(s[i:i + n])
                if j is not None:
                    counts[j] = counts.get(j, 0) + 1
        v = np.zeros(len(self.idf), dtype=np.float32)
        for j, c in counts.items():
            v[j] = (1.0 + np.log(c)) if self.sublinear_tf else c
        v *= self.idf
        nrm = np.linalg.norm(v)
        return v / nrm if nrm > 0 else v

    def _nn_proba(self, text):
        a = self._ngram_vector(text)[None, :]
        for i in range(len(self.W)):
            z = a @ self.W[i] + self.b[i]
            a = 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60))) if i == len(self.W) - 1 \
                else np.maximum(z, 0.0)
        return float(a.ravel()[0])

    def _band(self, p, t):
        """Coarse risk band. The gap between t and 2t is deliberately wide:
        the models rank far better than they separate."""
        if p >= min(0.95, 2.0 * t):
            return "high"
        if p >= t:
            return "elevated"
        if p >= 0.5 * t:
            return "low"
        return "minimal"

    def predict(self, url: str) -> dict:
        host = self.hostname(url)
        if not host or " " in host or "." not in host or host.startswith("."):
            raise ValueError(
                "could not read a hostname from that input - paste a full URL, "
                "for example https://example.com/login")
        x = np.asarray(extract_features(host), dtype=np.float64)
        p_rf = self._forest_proba(x)
        p_nn = self._nn_proba(host)
        p_en = (p_rf + p_nn) / 2.0
        op = self.operating_point
        out = {"url": url, "hostname": host, "operating_point": op, "models": {}}
        for name, p in (("forest", p_rf), ("charnn", p_nn), ("ensemble", p_en)):
            t = self.thresholds[name][op]
            out["models"][name] = {
                "probability": round(float(p), 4),
                "threshold": round(float(t), 4),
                "flagged": bool(p >= t),
            }
        out["score"] = int(round(100 * p_en))
        out["band"] = self._band(p_en, self.thresholds["ensemble"][op])
        out["flagged"] = bool(p_en >= self.thresholds["ensemble"][op])
        out["signals"] = lexical_signals(url)
        return out


def lexical_signals(url: str) -> list[dict]:
    """Interpretable red flags computed on the FULL url, for display only.

    These are rules a human can check, not model output. They are shown next to
    the model scores because the models judge the hostname alone.
    """
    p = split_url(url if "://" in url else "http://" + url.lstrip("/"))
    host, path = p["host"], p["path"]
    f = dict(zip(FEATURE_NAMES, extract_features(url)))
    out = []

    def add(ok, label, detail):
        if ok:
            out.append({"label": label, "detail": detail})

    add(p["scheme"] != "https", "No HTTPS",
        "The link does not use an encrypted https:// connection.")
    add(bool(p["userinfo"]), "Userinfo '@' trick",
        f"Everything before '@' is ignored by the browser; the real host is '{host}'.")
    add(f["is_ip_host"] == 1, "Raw IP address as host",
        "Legitimate sites almost always use a domain name, not a bare IP.")
    add(f["has_punycode"] == 1, "Punycode host (xn--)",
        "Non-Latin characters can imitate a familiar brand.")
    add(f["brand_outside_domain"] == 1, "Brand name outside the real domain",
        "A well-known brand appears somewhere other than the registered domain.")
    add(f["risky_tld"] == 1, "High-abuse top-level domain",
        f"'.{host.rsplit('.', 1)[-1]}' is a cheap TLD heavily used for abuse.")
    add(f["n_subdomains"] >= 4, "Unusually many subdomains",
        f"{int(f['n_subdomains'])} subdomain levels can hide the real destination.")
    add(f["n_suspicious_words"] >= 2, "Credential-themed words",
        "Words such as login / verify / account appear in the link.")
    add(f["is_shortener"] == 1, "URL shortener",
        "The real destination is hidden behind a shortening service.")
    add(f["n_double_slash"] >= 1, "Embedded '//' redirect",
        "A '//' after the host often signals an open redirect.")
    add(f["host_digit_ratio"] > 0.3, "Digit-heavy hostname",
        "Machine-generated hosts are common in bulk phishing campaigns.")
    add(len(url) > 100, "Very long URL",
        f"{len(url)} characters; length is used to push the real domain out of view.")
    add(bool(p["port"]), "Explicit non-standard port",
        f"Port {p['port']} is unusual for a public website.")
    return out


if __name__ == "__main__":
    export()
