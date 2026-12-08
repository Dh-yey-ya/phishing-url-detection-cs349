"""Shared loading + feature caching so every script sees identical splits."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from src.data import PROCESSED, get_splits
from src.features import extract_matrix, FEATURE_NAMES

SPLITS = ("train", "val", "test")


def load_track(track: str, seed: int = 349, cache: bool = True) -> dict:
    """Return {split: {'text','url','y','X'}} with hand-crafted features cached."""
    PROCESSED.mkdir(parents=True, exist_ok=True)
    cache_f = PROCESSED / f"{track}_seed{seed}.npz"
    splits = get_splits(track, seed=seed)

    if cache and cache_f.exists():
        z = np.load(cache_f, allow_pickle=True)
        if int(z["n_features"]) == len(FEATURE_NAMES):
            out = {}
            for s in SPLITS:
                out[s] = {
                    "text": z[f"{s}_text"], "url": z[f"{s}_url"],
                    "y": z[f"{s}_y"], "X": z[f"{s}_X"],
                }
            return out

    out, payload = {}, {"n_features": len(FEATURE_NAMES)}
    for s in SPLITS:
        d = splits[s]
        t0 = time.time()
        X = extract_matrix(d["text"].tolist())
        print(f"  features[{track}/{s}] {X.shape} in {time.time()-t0:.1f}s", flush=True)
        out[s] = {"text": d["text"].to_numpy(), "url": d["url"].to_numpy(),
                  "y": d["y"].to_numpy(), "X": X}
        payload[f"{s}_text"] = out[s]["text"]
        payload[f"{s}_url"] = out[s]["url"]
        payload[f"{s}_y"] = out[s]["y"]
        payload[f"{s}_X"] = X
    if cache:
        np.savez_compressed(cache_f, **payload)
    return out


def standardize(Xtr, *others):
    """Z-score using training statistics only."""
    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0)
    sd[sd == 0] = 1.0
    return ((Xtr - mu) / sd, *[(X - mu) / sd for X in others]), (mu, sd)
