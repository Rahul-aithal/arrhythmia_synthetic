"""
Step 2 — Preprocess Kaggle ECG Heartbeat Dataset
Each row = 187 signal values + 1 label. Already segmented + normalised.
Saves: processed/X_train.npy, X_test.npy, y_train.npy, y_test.npy
"""
import numpy as np
import pandas as pd
from pathlib import Path

BASE_DIR      = Path(__file__).parent
KAGGLE_DIR    = BASE_DIR / "data" / "kaggle"
PROCESSED_DIR = BASE_DIR / "processed"
PROCESSED_DIR.mkdir(exist_ok=True)

CLASS_NAMES = {0:"Normal",1:"Supraventricular",2:"Ventricular",3:"Fusion",4:"Unknown/Paced"}

def load_csv(fpath):
    print(f"  Loading {fpath.name} ...")
    df = pd.read_csv(fpath, header=None)
    X  = df.iloc[:, :187].values.astype(np.float32)
    y  = df.iloc[:, 187].values.astype(np.int64)
    print(f"    Shape: {X.shape}")
    return X, y

if __name__ == "__main__":
    print("="*60); print("STEP 2 — Load Kaggle ECG Dataset"); print("="*60)
    train_path = KAGGLE_DIR / "mitbih_train.csv"
    test_path  = KAGGLE_DIR / "mitbih_test.csv"
    if not train_path.exists() or not test_path.exists():
        print("✗ CSV files not found. Run step1 first."); exit(1)
    X_train, y_train = load_csv(train_path)
    X_test,  y_test  = load_csv(test_path)
    print("\n  Normalising to [-1, 1] ...")
    X_train = X_train * 2.0 - 1.0
    X_test  = X_test  * 2.0 - 1.0
    print(f"\nTotal train: {len(X_train)}  |  Total test: {len(X_test)}")
    print("\nClass distribution (train):")
    for c in range(5):
        n = (y_train==c).sum()
        print(f"  Class {c} ({CLASS_NAMES[c]:<22}): {n:>6} ({100*n/len(y_train):.1f}%)")
    np.save(PROCESSED_DIR/"X_train.npy", X_train)
    np.save(PROCESSED_DIR/"X_test.npy",  X_test)
    np.save(PROCESSED_DIR/"y_train.npy", y_train)
    np.save(PROCESSED_DIR/"y_test.npy",  y_test)
    print(f"\n✓ Saved to {PROCESSED_DIR}/")
    print("Run step3_train_gan.py next.")
