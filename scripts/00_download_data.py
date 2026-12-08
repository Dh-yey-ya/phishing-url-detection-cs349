"""Download and extract the PhiUSIIL Phishing URL Dataset (UCI, CC BY 4.0)."""
import sys, zipfile, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
URL = "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"
CSV = RAW / "PhiUSIIL_Phishing_URL_Dataset.csv"


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    if CSV.exists():
        print(f"already present: {CSV}")
        return 0
    zp = RAW / "phiusiil.zip"
    print(f"downloading {URL}")
    urllib.request.urlretrieve(URL, zp)
    with zipfile.ZipFile(zp) as z:
        z.extractall(RAW)
    print(f"extracted to {CSV}  ({CSV.stat().st_size/1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
