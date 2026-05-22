"""Step 7: Export final dataset + comparison plot."""
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR      = Path(__file__).parent
PROCESSED_DIR = BASE_DIR / "processed"
OUTPUTS_DIR   = BASE_DIR / "outputs"

import sys; sys.path.insert(0, str(BASE_DIR))
from models_def import CLASS_NAMES, N_CLASSES

CLASS_NAMES_LIST = [CLASS_NAMES[i] for i in range(N_CLASSES)]

if __name__ == "__main__":
    print("="*60); print("STEP 7 — Export Dataset + Plots"); print("="*60)

    X = np.load(OUTPUTS_DIR/"verified_X.npy")
    y = np.load(OUTPUTS_DIR/"verified_y.npy")
    confs = np.load(OUTPUTS_DIR/"verified_conf.npy")

    # CSV
    rows = []
    for i, (sig, label, conf) in enumerate(zip(X, y, confs)):
        rows.append({
            "sample_id": i, "true_label": int(label),
            "class_name": CLASS_NAMES[int(label)],
            "confidence_score": round(float(conf), 4),
            "mean_amplitude": round(float(sig.mean()), 4),
            "std_amplitude":  round(float(sig.std()),  4),
            "max_amplitude":  round(float(sig.max()),  4),
            "min_amplitude":  round(float(sig.min()),  4),
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUTS_DIR/"synthetic_ecg_dataset.csv", index=False)
    print(f"✓ CSV saved: {len(df)} samples")

    # Comparison plot: real vs synthetic
    X_real = np.load(PROCESSED_DIR/"X_test.npy")
    y_real = np.load(PROCESSED_DIR/"y_test.npy")

    fig, axes = plt.subplots(N_CLASSES, 2, figsize=(14, 3*N_CLASSES), facecolor='#0d1117')
    colors = ['#00C896','#FF6B6B','#FFD93D','#6BCEFF','#FF9F43']
    for c in range(N_CLASSES):
        # Real
        ax_r = axes[c][0]; ax_r.set_facecolor('#1a1f2e')
        real_idx = np.where(y_real==c)[0][:20]
        for i in real_idx: ax_r.plot(X_real[i], alpha=0.4, color='white', lw=0.7)
        ax_r.plot(X_real[real_idx].mean(0), color=colors[c], lw=2)
        ax_r.set_title(f"REAL — {CLASS_NAMES[c]}", color='white', fontsize=9)
        ax_r.tick_params(colors='white')
        # Synthetic
        ax_s = axes[c][1]; ax_s.set_facecolor('#1a1f2e')
        syn_idx = np.where(y==c)[0][:20]
        for i in syn_idx: ax_s.plot(X[i], alpha=0.4, color=colors[c], lw=0.7)
        if len(syn_idx): ax_s.plot(X[syn_idx].mean(0), color='white', lw=2)
        ax_s.set_title(f"SYNTHETIC — {CLASS_NAMES[c]}", color='white', fontsize=9)
        ax_s.tick_params(colors='white')
    plt.suptitle("Real vs Synthetic ECG Comparison", color='white', fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR/"ecg_comparison.png", dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    print("✓ ecg_comparison.png saved")
    print("\nPipeline complete! ✓")
