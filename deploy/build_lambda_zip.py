"""Build a Linux-compatible AWS Lambda deployment zip, without Docker.

pip is asked for manylinux wheels explicitly, so the package is valid on
Lambda even though it is assembled on Windows. Only the runtime dependencies
go in (Flask + NumPy): scikit-learn, pandas, SciPy and matplotlib are training
-only and would bloat the package past the Lambda limits.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build" / "lambda"
OUT = ROOT / "build" / "phishing-url-checker-lambda.zip"

RUNTIME_DEPS = ["flask>=3.0", "numpy>=1.26"]
COPY = [
    ("src/__init__.py", "src/__init__.py"),
    ("src/features.py", "src/features.py"),
    ("src/serving.py", "src/serving.py"),
    ("app/app.py", "app/app.py"),
    ("app/templates/index.html", "app/templates/index.html"),
    ("models/serving.npz", "models/serving.npz"),
    ("models/serving_meta.json", "models/serving_meta.json"),
    ("deploy/lambda_handler.py", "lambda_handler.py"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--python-version", default="3.12")
    ap.add_argument("--platform", default="manylinux2014_x86_64",
                    help="use manylinux2014_aarch64 for Graviton/arm64 Lambda")
    args = ap.parse_args()

    if BUILD.exists():
        shutil.rmtree(BUILD)
    BUILD.mkdir(parents=True)

    cmd = [sys.executable, "-m", "pip", "install", "--no-cache-dir", "--quiet",
           "--only-binary=:all:", "--platform", args.platform,
           "--implementation", "cp", "--python-version", args.python_version,
           "--target", str(BUILD), *RUNTIME_DEPS]
    print("installing runtime dependencies for Lambda ...")
    subprocess.run(cmd, check=True)

    for src, dst in COPY:
        d = BUILD / dst
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / src, d)

    # strip test suites and metadata that only waste package space
    for pat in ("**/tests", "**/test", "**/*.dist-info/RECORD"):
        for p in BUILD.glob(pat):
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        OUT.unlink()
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in sorted(BUILD.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                z.write(p, p.relative_to(BUILD).as_posix())

    unpacked = sum(f.stat().st_size for f in BUILD.rglob("*") if f.is_file())
    print(f"\n  package : {OUT}")
    print(f"  zipped  : {OUT.stat().st_size/1e6:6.1f} MB  (direct-upload limit 50 MB)")
    print(f"  unpacked: {unpacked/1e6:6.1f} MB  (Lambda limit 250 MB)")
    print(f"  handler : lambda_handler.handler")
    return 0


if __name__ == "__main__":
    sys.exit(main())
