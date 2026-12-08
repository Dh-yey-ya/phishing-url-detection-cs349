"""Build de-duplicated, domain-grouped, stratified splits for all three tracks
and cache the hand-crafted feature matrices."""
import sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import TRACKS           # noqa: E402
from src.pipeline import load_track   # noqa: E402


def main():
    for t in TRACKS:
        print(f"\n=== track: {t} ===")
        t0 = time.time()
        d = load_track(t)
        for s in ("train", "val", "test"):
            y = d[s]["y"]
            print(f"  {s:<6s} n={len(y):>7,}  phishing={y.mean():.4f}")
        print(f"  done in {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
