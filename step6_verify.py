"""Step 6: Verify synthetic samples using trained classifier."""
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from tqdm import tqdm

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

BASE_DIR      = Path(__file__).parent
MODELS_DIR    = BASE_DIR / "models"
OUTPUTS_DIR   = BASE_DIR / "outputs"

import sys; sys.path.insert(0, str(BASE_DIR))
from models_def import VerifierCNN, N_CLASSES, CLASS_NAMES

CONFIDENCE_THRESHOLD = 0.80

if __name__ == "__main__":
    print("="*60); print("STEP 6 — Verify Synthetic Samples"); print("="*60)

    X = np.load(OUTPUTS_DIR/"synthetic_X.npy")
    y = np.load(OUTPUTS_DIR/"synthetic_y.npy")
    print(f"  Loaded {len(X)} synthetic samples")

    model = VerifierCNN(N_CLASSES).to(device)
    model.load_state_dict(torch.load(MODELS_DIR/"verifier_final.pt", map_location=device))
    model.eval()

    all_conf, all_pred = [], []
    X_t = torch.tensor(X, dtype=torch.float32)
    with torch.no_grad():
        for i in tqdm(range(0, len(X_t), 256), desc="Verifying"):
            xb = X_t[i:i+256].to(device)
            probs = F.softmax(model(xb), dim=1)
            conf, pred = probs.max(1)
            all_conf.append(conf.cpu().numpy())
            all_pred.append(pred.cpu().numpy())

    confs = np.concatenate(all_conf)
    preds = np.concatenate(all_pred)
    accepted = (preds == y) & (confs >= CONFIDENCE_THRESHOLD)

    print(f"\nResults:")
    print(f"  Total generated : {len(X)}")
    print(f"  Total accepted  : {accepted.sum()} ({100*accepted.mean():.1f}%)")
    print(f"\nPer-class breakdown:")
    for c in range(N_CLASSES):
        mask = y == c
        acc_c = accepted[mask]
        print(f"  Class {c} ({CLASS_NAMES[c]:<22}): {acc_c.sum()}/{mask.sum()} ({100*acc_c.mean():.1f}%)")

    np.save(OUTPUTS_DIR/"verified_X.npy", X[accepted])
    np.save(OUTPUTS_DIR/"verified_y.npy", y[accepted])
    np.save(OUTPUTS_DIR/"verified_conf.npy", confs[accepted])
    print(f"\n✓ Saved verified_X.npy  shape: {X[accepted].shape}")
    print("Run step7_export.py next.")
