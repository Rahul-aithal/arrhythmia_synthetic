"""
Step 1 — Kaggle ECG Heartbeat Dataset
Place these 2 files in data/kaggle/:
  - mitbih_train.csv
  - mitbih_test.csv
Download from: https://www.kaggle.com/datasets/shayanfazeli/heartbeat
"""
from pathlib import Path
BASE_DIR   = Path(__file__).parent
KAGGLE_DIR = BASE_DIR / "data" / "kaggle"
KAGGLE_DIR.mkdir(parents=True, exist_ok=True)
REQUIRED = ["mitbih_train.csv", "mitbih_test.csv"]
print("="*60)
print("STEP 1 — Check Kaggle ECG Dataset Files")
print("="*60)
print(f"\nLooking in: {KAGGLE_DIR}\n")
all_ok = True
for fname in REQUIRED:
    fpath = KAGGLE_DIR / fname
    if fpath.exists():
        size_mb = fpath.stat().st_size / 1e6
        print(f"  ✓ {fname}  ({size_mb:.1f} MB)")
    else:
        print(f"  ✗ {fname}  NOT FOUND")
        print(f"    → Copy it to: {KAGGLE_DIR}")
        all_ok = False
if all_ok:
    print("\n✓ All files present. Run step2_preprocess.py next.")
else:
    print("\n✗ Missing files. Download from:")
    print("  https://www.kaggle.com/datasets/shayanfazeli/heartbeat")
