"""Flask demo for the phishing URL checker.

Serves the hard-track ensemble (from-scratch random forest + from-scratch
character n-gram network) behind a small JSON API and a single page.

Deliberately honest about what it is: the models judge the HOSTNAME only, and
at the 5% false-positive operating point they catch under half of phishing
domains. The page says so rather than presenting a verdict as fact.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from flask import Flask, jsonify, render_template, request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.serving import Predictor   # noqa: E402

app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False

_predictor = None


def get_predictor() -> Predictor:
    """Lazy singleton so container start-up stays fast."""
    global _predictor
    if _predictor is None:
        _predictor = Predictor()
    return _predictor


EXAMPLES = [
    ("https://www.northwestern.edu", "a university homepage"),
    ("https://github.com", "a site everybody knows"),
    ("http://paypal.com.secure-login.tk/verify", "brand name outside the real domain"),
    ("http://192.168.1.5/login.php", "raw IP address as the host"),
    ("https://secure-appleid.apple.com.verify-account.cf/signin", "long look-alike chain"),
]


@app.get("/")
def index():
    p = get_predictor()
    m = p.meta["test_metrics"]["ensemble"]["at_fpr05"]
    return render_template("index.html", examples=EXAMPLES, stats={
        "precision": f"{m['precision']*100:.0f}",
        "recall": f"{m['recall']*100:.0f}",
        "auc": f"{m['roc_auc']*100:.0f}",
        "trees": p.meta["n_trees"],
        "vocab": len(p.vocab),
    })


@app.post("/api/check")
def api_check():
    data = request.get_json(silent=True) or request.form
    url = (data.get("url") or "").strip()
    if not url:
        return jsonify({"error": "provide a url"}), 400
    if len(url) > 2048:
        return jsonify({"error": "url too long (max 2048 characters)"}), 400
    try:
        return jsonify(get_predictor().predict(url))
    except ValueError as e:
        return jsonify({"error": str(e)}), 400


@app.get("/healthz")
def healthz():
    """Liveness probe for App Runner / ECS / ALB target groups."""
    return jsonify({"status": "ok", "model": get_predictor().meta["track"]})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8080)),
            debug=bool(os.environ.get("FLASK_DEBUG")))
