"""Audit PhiUSIIL for collection artifacts (shortcuts) before trusting any model.

Motivation: the project proposal flagged the risk that near-100% accuracy would
mean the model had learned how the data was COLLECTED rather than what phishing
looks like. This script tests that directly, and it is the reason the project
reports three evaluation tracks instead of one headline number.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_raw, dedupe, make_track, _has_path   # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "tables"


def pct(x):
    return f"{100*x:6.2f}%"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = dedupe(load_raw())
    legit, phish = df[df.y == 0], df[df.y == 1]
    lines = []

    def say(s=""):
        print(s)
        lines.append(s)

    say("=" * 78)
    say("PhiUSIIL COLLECTION-ARTIFACT AUDIT")
    say("=" * 78)
    say(f"URLs after de-duplication : {len(df):,}  "
        f"(legitimate {len(legit):,} / phishing {len(phish):,})")
    say(f"duplicates removed        : {df.attrs.get('n_dropped', 0):,}")
    say()

    say("-- 1. surface-form prefixes " + "-" * 50)
    say(f"{'prefix':<22s}{'legitimate':>12s}{'phishing':>12s}")
    for p in ("https://", "http://", "https://www.", "http://www."):
        say(f"{p:<22s}{pct(legit.url.str.startswith(p).mean()):>12s}"
            f"{pct(phish.url.str.startswith(p).mean()):>12s}")
    say()

    say("-- 2. URL structure " + "-" * 58)
    lp = legit.url.map(_has_path)
    pp = phish.url.map(_has_path)
    say(f"{'has a path or query':<22s}{pct(lp.mean()):>12s}{pct(pp.mean()):>12s}")
    say(f"{'mean URL length':<22s}{legit.url.str.len().mean():>11.1f}"
        f"{phish.url.str.len().mean():>12.1f}")
    say(f"{'max URL length':<22s}{legit.url.str.len().max():>11d}"
        f"{phish.url.str.len().max():>12d}")
    say()

    say("-- 3. a ONE-LINE rule that needs no machine learning " + "-" * 25)
    rule = (~df.url.str.startswith("https://www.")).astype(int)
    tp = int(((rule == 1) & (df.y == 1)).sum())
    fp = int(((rule == 1) & (df.y == 0)).sum())
    fn = int(((rule == 0) & (df.y == 1)).sum())
    acc = float((rule == df.y).mean())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    say('   rule: "URL does not start with https://www."  =>  predict PHISHING')
    say(f"   accuracy {pct(acc)}   precision {pct(prec)}   recall {pct(rec)}")
    say(f"   false positives: {fp}   false negatives: {fn}")
    say()

    say("-- 4. what each evaluation track does about it " + "-" * 31)
    for t in ("raw", "normalized", "hard"):
        d = make_track(df, t)
        r = (~d.text.str.startswith("https://www.")).astype(int)
        a = float((r == d.y).mean())
        say(f"   {t:<11s} n={len(d):>7,}  phishing={pct(d.y.mean())}  "
            f"same rule now scores {pct(a)} accuracy")
    say()
    say("READING: on the raw track a single hand-written string test is already")
    say("within ~1 point of any model we could train, so raw-track scores say")
    say("almost nothing about phishing detection. The 'hard' track removes both")
    say("artifacts and is the honest comparison used for the project's claims.")
    say("=" * 78)

    (OUT / "leakage_audit.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nsaved -> {OUT/'leakage_audit.txt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
