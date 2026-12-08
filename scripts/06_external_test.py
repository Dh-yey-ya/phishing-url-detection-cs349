"""Test the trained models on CURRENT, independently-collected URLs.

PhiUSIIL was collected in 2023-2024. The proposal raised two risks that only an
external set can settle: that near-perfect scores come from collection
artifacts, and that phishing tactics drift. This script therefore scores the
hard-track models on data they have never seen, from different sources:

  phishing    phishing.army extended blocklist (bare domains, refreshed daily)
  phishing    OpenPhish community feed (live full URLs)
  legitimate  Cisco Umbrella top-1M most-queried domains

Caveats, stated plainly: Umbrella ranks domains by query volume, so
"legitimate" here means "very widely resolved", not "verified benign"; and each
feed carries its own collection bias. Any hostname that also appears in
PhiUSIIL, or in the opposing feed, is removed before scoring.

Umbrella is dominated by SUBDOMAIN hostnames (86% have 3+ labels) while
PhiUSIIL's legitimate class is 86% bare registrable domains, so results are
reported twice: "as-collected", and "structure-matched" where both sides are
restricted to two-label domains. The second is the fair comparison.
"""
import argparse
import json
import pickle
import sys
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import dedupe, load_raw, strip_scheme_www            # noqa: E402
from src.evaluate import HEADER, format_row, metrics               # noqa: E402
from src.features import extract_matrix                            # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "data" / "external"
TAB = ROOT / "results" / "tables"
UA = "Mozilla/5.0 (compatible; cs349-coursework/1.0)"

SOURCES = {
    "openphish.txt": "https://openphish.com/feed.txt",
    "phishing_army.txt": "https://phishing.army/download/phishing_army_blocklist_extended.txt",
    "umbrella.zip": "https://s3-us-west-1.amazonaws.com/umbrella-static/top-1m.csv.zip",
}


def fetch(name, url, force=False):
    p = EXT / name
    if p.exists() and not force:
        print(f"  cached {name} ({p.stat().st_size/1e6:.1f} MB)")
        return p
    print(f"  downloading {name} ...", flush=True)
    with urlopen(Request(url, headers={"User-Agent": UA}), timeout=90) as r:
        p.write_bytes(r.read())
    print(f"  saved {name} ({p.stat().st_size/1e6:.1f} MB)")
    return p


def host_of(u):
    s = strip_scheme_www(u).split("/", 1)[0].split("?", 1)[0]
    s = s.rsplit("@", 1)[-1]
    if not s.startswith("[") and ":" in s:
        s = s.rsplit(":", 1)[0]
    return s.strip().strip(".").lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-phish", type=int, default=10000)
    ap.add_argument("--n-legit", type=int, default=20000)
    ap.add_argument("--force-download", action="store_true")
    ap.add_argument("--seed", type=int, default=349)
    args = ap.parse_args()
    EXT.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    print("fetching feeds")
    for n, u in SOURCES.items():
        fetch(n, u, args.force_download)

    army_raw = (EXT / "phishing_army.txt").read_text("utf-8", errors="ignore").splitlines()
    army = set()
    for line in army_raw:
        line = line.strip()
        if line and not line.startswith("#"):
            h = host_of(line)
            if h:
                army.add(h)

    openphish = [l.strip() for l in
                 (EXT / "openphish.txt").read_text("utf-8", errors="ignore").splitlines()
                 if l.strip()]

    with zipfile.ZipFile(EXT / "umbrella.zip") as z:
        raw = z.read(z.namelist()[0]).decode("utf-8", errors="ignore")
    umb = []
    for line in raw.splitlines():
        parts = line.split(",")
        if len(parts) == 2:
            h = host_of(parts[1])
            if h.count(".") >= 1:
                umb.append(h)

    print(f"\n  phishing.army domains : {len(army):,}")
    print(f"  openphish live URLs   : {len(openphish):,}")
    print(f"  umbrella domains      : {len(umb):,}")

    seen = {host_of(u) for u in dedupe(load_raw())["url"]}
    umb_head = umb[:200000]
    umb_set = set(umb_head)
    legit_pool = [h for h in umb_head if h not in army and h not in seen]
    phish_pool = sorted(army - seen - umb_set)
    print("  after removing PhiUSIIL hostnames and feed overlap:")
    print(f"    legitimate pool {len(legit_pool):,}   phishing pool {len(phish_pool):,}")

    def build_set(legit_src, phish_src, label):
        n_p = min(args.n_phish, len(phish_src))
        n_l = min(args.n_legit, len(legit_src))
        ph = list(rng.choice(np.asarray(phish_src, dtype=object), n_p, replace=False))
        lg = list(rng.choice(np.asarray(legit_src, dtype=object), n_l, replace=False))
        yy = np.r_[np.ones(n_p, dtype=int), np.zeros(n_l, dtype=int)]
        print(f"  [{label}] {len(yy):,} hostnames "
              f"({n_p:,} phishing / {n_l:,} legitimate)")
        return ph + lg, yy

    def two_label(h):
        return h.count(".") == 1

    sets = {
        "as-collected": build_set(legit_pool, phish_pool, "as-collected"),
        "structure-matched": build_set([h for h in legit_pool if two_label(h)],
                                       [h for h in phish_pool if two_label(h)],
                                       "structure-matched (2-label domains)"),
    }

    lines, results = [], {}

    def say(s=""):
        print(s)
        lines.append(s)

    with open(ROOT / "models" / "features_hard.pkl", "rb") as f:
        rf = pickle.load(f)["models"]["my_forest"]
    with open(ROOT / "models" / "charnn_hard.pkl", "rb") as f:
        o = pickle.load(f)
    vec, nn, nn_thr = o["vectorizer"], o["nn"], o["threshold"]
    jf = json.loads((TAB / "feature_models.json").read_text())
    rf_thr = jf["results"]["hard"]["my_forest @tuned"]["threshold"]

    for set_name, (texts, y) in sets.items():
        s_rf = rf.predict_proba(extract_matrix(texts))
        s_nn = nn.predict_proba(vec.transform(texts))
        say("")
        say("=" * 92)
        say(f"EXTERNAL TEST [{set_name}]: hard-track models, independently collected")
        say("=" * 92)
        say(HEADER)
        say("-" * len(HEADER))
        for name, sc, thr in (("my_forest @tuned", s_rf, rf_thr),
                              ("charnn @tuned", s_nn, nn_thr)):
            m = metrics(y, (sc >= thr).astype(int), sc)
            results[f"{set_name}/{name}"] = m
            say(format_row(name, m))

    say("")
    say("for reference, the same models on the held-out PhiUSIIL hard test split:")
    jn = json.loads((TAB / "charnn_models.json").read_text())
    say(format_row("my_forest (PhiUSIIL)", jf["results"]["hard"]["my_forest @tuned"]))
    say(format_row("charnn (PhiUSIIL)", jn["results"]["hard"]["charnn @tuned"]))

    op_hosts = [host_of(u) for u in openphish]
    oh = [h for h in op_hosts if h and h not in seen]
    if oh:
        sr = rf.predict_proba(extract_matrix(oh))
        sn = nn.predict_proba(vec.transform(oh))
        say("")
        say(f"OpenPhish live feed ({len(oh)} unseen hostnames), recall only:")
        say(f"  random forest   caught {int((sr >= rf_thr).sum()):4d}/{len(oh)}"
            f" = {100*(sr >= rf_thr).mean():5.1f}%")
        say(f"  char n-gram net caught {int((sn >= nn_thr).sum()):4d}/{len(oh)}"
            f" = {100*(sn >= nn_thr).mean():5.1f}%")
        results["openphish_recall"] = {
            "n": len(oh),
            "forest": float((sr >= rf_thr).mean()),
            "charnn": float((sn >= nn_thr).mean()),
        }
    say("=" * 92)

    (TAB / "external_test.txt").write_text("\n".join(lines), encoding="utf-8")
    with open(TAB / "external_test.json", "w") as f:
        json.dump(results, f, indent=2, default=float)
    print(f"\nsaved -> {TAB/'external_test.txt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
