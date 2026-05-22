"""Step 4: Generate 5000 synthetic ECG samples (1000 per class)."""
import numpy as np
import torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

BASE_DIR    = Path(__file__).parent
MODELS_DIR  = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
OUTPUTS_DIR.mkdir(exist_ok=True)

import sys; sys.path.insert(0, str(BASE_DIR))
from models_def import Generator, LATENT_DIM, N_CLASSES, CLASS_NAMES

CLASS_NAMES_LIST = [CLASS_NAMES[i] for i in range(N_CLASSES)]

def load_generator():
    G = Generator().to(device)
    p = MODELS_DIR / "generator_final.pt"
    if p.exists():
        state_dict = torch.load(p, map_location=device)
    else:
        ckpts = sorted(MODELS_DIR.glob("gan_epoch_*.pt"))
        if not ckpts:
            raise FileNotFoundError("No generator found. Run step3 first.")
        c = torch.load(ckpts[-1], map_location=device)
        state_dict = c['G_state']
        print(f"  Loaded checkpoint: {ckpts[-1].name}")
    # Fix key mismatch: "net.*" -> "model.*"
    fixed = {k.replace("net.", "model."): v for k, v in state_dict.items()}
    G.load_state_dict(fixed)
    G.eval()
    print(f"  Generator loaded.")
    return G

def generate_class(G, class_id, n=1000, seed=None):
    if seed is not None: torch.manual_seed(seed)
    oh = torch.zeros(1, N_CLASSES, device=device); oh[0, class_id] = 1.0
    batches = []; rem = n
    while rem > 0:
        bsz = min(500, rem)
        z = torch.randn(bsz, LATENT_DIM, device=device)
        with torch.no_grad():
            s = G(z, oh.expand(bsz,-1)).cpu().numpy()
        batches.append(s); rem -= bsz
    return np.concatenate(batches)

if __name__ == "__main__":
    print("="*60); print("STEP 4 — Generate Synthetic ECG"); print("="*60)
    G = load_generator()
    all_X, all_y = [], []
    for c in range(N_CLASSES):
        print(f"  Class {c} ({CLASS_NAMES_LIST[c]}) ...")
        s = generate_class(G, c, 1000, seed=42+c)
        all_X.append(s); all_y.append(np.full(1000, c, dtype=np.int64))
    X = np.concatenate(all_X); y = np.concatenate(all_y)
    np.save(OUTPUTS_DIR/"synthetic_X.npy", X)
    np.save(OUTPUTS_DIR/"synthetic_y.npy", y)
    print(f"\n✓ synthetic_X.npy {X.shape}")
    fig, axes = plt.subplots(1,5,figsize=(20,3),facecolor='#0d1117')
    for c in range(5):
        ax = axes[c]; ax.set_facecolor('#1a1f2e')
        idx = np.where(y==c)[0][:10]
        for i in idx: ax.plot(X[i], alpha=0.5, color='#00C896', lw=0.8)
        ax.set_title(CLASS_NAMES_LIST[c], color='white', fontsize=9)
        ax.tick_params(colors='white')
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR/"synthetic_samples_plot.png", dpi=120,
                bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    print("  Plot saved. Run step5_train_verifier.py next.")
