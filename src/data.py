"""Loading, de-duplication, de-biasing tracks and stratified splitting.

PhiUSIIL label convention: the published `label` column is 1 = LEGITIMATE,
0 = PHISHING. Everywhere in this project we use `y` with 1 = PHISHING, so that
precision/recall/F1 are reported for the phishing (positive, costly) class.

Three tracks are provided because the raw dataset contains a decisive
collection artifact (see scripts/02_leakage_audit.py):

  raw        URLs exactly as published. 100% of legitimate URLs begin with
             "https://www." and none has a path; a one-line rule scores ~99%.
  normalized Scheme and a leading "www." are stripped, which destroys the
             prefix artifact but keeps the "legit URLs never have a path" one.
  hard       normalized AND restricted to bare domains in BOTH classes, reduced
             to the bare hostname (no scheme, no "www.", no trailing slash), so
             the two classes are structurally comparable. This is the honest
             test of whether a phishing DOMAIN can be told from a legitimate one.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "PhiUSIIL_Phishing_URL_Dataset.csv"
PROCESSED = ROOT / "data" / "processed"

SCHEME_RE = re.compile(r"^[a-z][a-z0-9+.\-]*://", re.I)
TRACKS = ("raw", "normalized", "hard")


def strip_scheme_www(url: str) -> str:
    u = SCHEME_RE.sub("", url.strip())
    if u.lower().startswith("www."):
        u = u[4:]
    return u


def _has_path(url: str) -> bool:
    s = SCHEME_RE.sub("", url.strip())
    rest = s.split("/", 1)
    return (len(rest) > 1 and rest[1] not in ("", "/")) or "?" in s or "#" in s


def load_raw() -> pd.DataFrame:
    if not RAW_CSV.exists():
        raise FileNotFoundError(
            f"{RAW_CSV} not found. Run scripts/00_download_data.py first."
        )
    df = pd.read_csv(RAW_CSV, usecols=["URL", "label"])
    df["url"] = df["URL"].astype(str).str.strip()
    df["y"] = (1 - df["label"]).astype(int)      # 1 = phishing
    return df[["url", "y"]]


def dedupe(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicate URLs, and any URL appearing under both labels."""
    before = len(df)
    df = df.drop_duplicates(subset=["url"]).copy()
    conflicting = df.groupby("url")["y"].nunique()
    bad = set(conflicting[conflicting > 1].index)
    if bad:
        df = df[~df["url"].isin(bad)]
    df.attrs["n_dropped"] = before - len(df)
    return df.reset_index(drop=True)


def make_track(df: pd.DataFrame, track: str) -> pd.DataFrame:
    """Return a (possibly filtered) frame with a `text` column to learn from."""
    if track not in TRACKS:
        raise ValueError(f"unknown track {track!r}; expected one of {TRACKS}")
    out = df.copy()
    if track == "raw":
        out["text"] = out["url"]
        return out.reset_index(drop=True)

    out["text"] = out["url"].map(strip_scheme_www)
    if track == "normalized":
        return out.reset_index(drop=True)

    # hard: keep only bare domains (no path/query) so both classes look alike,
    # then reduce the text to the HOSTNAME itself. Stripping the trailing "/"
    # matters: 43% of phishing bare-domain URLs end in "/" and 0% of legitimate
    # ones do, which is a third collection artifact and would otherwise leak.
    keep = ~out["url"].map(_has_path)
    out = out[keep].copy()
    out["text"] = (out["text"].str.split("/", n=1).str[0]
                              .str.split("?", n=1).str[0]
                              .str.strip().str.lower().str.strip("."))
    out = out[out["text"].str.len() > 0]
    # de-duplicate again: stripping scheme/slash can collide http/https variants
    out = out.drop_duplicates(subset=["text"])
    return out.reset_index(drop=True)


def registrable_domain(url: str) -> str:
    """Naive eTLD+1 used only as a grouping key for splitting."""
    host = SCHEME_RE.sub("", url.strip()).split("/", 1)[0].split("?", 1)[0]
    host = host.rsplit("@", 1)[-1]
    if not host.startswith("[") and ":" in host:
        host = host.rsplit(":", 1)[0]
    host = host.lower().strip(".")
    labels = [l for l in host.split(".") if l]
    if len(labels) <= 2:
        return host
    return ".".join(labels[-2:])


def stratified_split(df: pd.DataFrame, seed: int = 349,
                     fracs=(0.70, 0.15, 0.15)) -> dict[str, pd.DataFrame]:
    """Stratified 70/15/15 train/val/test split, grouped by registrable domain
    so that no domain straddles two splits.

    Without grouping, hundreds of phishing URLs hosted on the same abused
    domain (e.g. many paths under one free-hosting site) land on both sides of
    the split and the test score measures memorisation, not generalisation.
    Groups are assigned whole; strata are kept balanced by filling each split
    toward its target share within each class.
    """
    rng = np.random.default_rng(seed)
    names = ("train", "val", "test")
    picked = {n: [] for n in names}

    grp_key = df["url"].map(registrable_domain).to_numpy()
    y = df["y"].to_numpy()

    for label in np.unique(y):
        mask = np.flatnonzero(y == label)
        keys = grp_key[mask]
        order = np.argsort(keys, kind="stable")
        keys_sorted, mask_sorted = keys[order], mask[order]
        # boundaries of each group in the sorted array
        bounds = np.flatnonzero(np.r_[True, keys_sorted[1:] != keys_sorted[:-1]])
        starts, ends = bounds, np.r_[bounds[1:], len(keys_sorted)]
        sizes = ends - starts

        gi = rng.permutation(len(starts))            # randomise ties
        gi = gi[np.argsort(-sizes[gi], kind="stable")]  # largest groups first

        n_total = len(mask)
        targets = np.array([f * n_total for f in fracs], dtype=float)
        filled = np.zeros(3)
        for g in gi:
            j = int(np.argmax(targets - filled))
            picked[names[j]].append(mask_sorted[starts[g]:ends[g]])
            filled[j] += sizes[g]

    return {n: df.iloc[np.concatenate(picked[n])]
                 .sample(frac=1.0, random_state=seed).reset_index(drop=True)
            for n in names}


def get_splits(track: str, seed: int = 349) -> dict[str, pd.DataFrame]:
    df = make_track(dedupe(load_raw()), track)
    return stratified_split(df, seed=seed)


def subsample(df: pd.DataFrame, n: int, seed: int = 349) -> pd.DataFrame:
    """Class-stratified subsample, used for the slower from-scratch models."""
    if n >= len(df):
        return df
    parts = []
    for _, grp in df.groupby("y"):
        k = max(1, int(round(n * len(grp) / len(df))))
        parts.append(grp.sample(n=min(k, len(grp)), random_state=seed))
    return pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)
