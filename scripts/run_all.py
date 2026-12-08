"""Run the whole pipeline end to end, in order."""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS = [
    ("download data",        [sys.executable, "scripts/00_download_data.py"]),
    ("prepare splits",       [sys.executable, "scripts/01_prepare_data.py"]),
    ("leakage audit",        [sys.executable, "scripts/02_leakage_audit.py"]),
    ("feature models",       [sys.executable, "scripts/03_train_features.py"]),
    ("char n-gram network",  [sys.executable, "scripts/04_train_nn.py"]),
    ("experiments + figures",[sys.executable, "scripts/05_experiments.py", "--track", "hard"]),
    ("external validation",  [sys.executable, "scripts/06_external_test.py"]),
    ("homework-based models", [sys.executable, "scripts/07_homework_models.py"]),
    ("build serving bundle", [sys.executable, "-m", "src.serving"]),
]


def main():
    t_all = time.time()
    for i, (name, cmd) in enumerate(STEPS, 1):
        print(f"\n{'='*78}\n[{i}/{len(STEPS)}] {name}\n{'='*78}", flush=True)
        t0 = time.time()
        r = subprocess.run(cmd, cwd=ROOT)
        if r.returncode != 0:
            return print(f"\nFAILED at step {i} ({name})") or r.returncode
        print(f"\n-- {name} finished in {time.time()-t0:.1f}s")
    print(f"\nall steps complete in {time.time()-t_all:.1f}s")
    print("run the demo with:  python app/app.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
