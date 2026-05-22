"""CLI for on-demand synthetic ECG generation."""
import argparse, numpy as np, torch, torch.nn.functional as F
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
from tqdm import tqdm

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BASE_DIR   = Path(__file__).parent
MODELS_DIR = BASE_DIR / "models"
import sys; sys.path.insert(0, str(BASE_DIR))
from models_def import Generator, VerifierCNN, LATENT_DIM, N_CLASSES, CLASS_NAMES

def load_generator():
    G = Generator().to(device)
    p = MODELS_DIR/"generator_final.pt"
    state_dict = torch.load(p, map_location=device)
    fixed = {k.replace("net.", "model."): v for k, v in state_dict.items()}
    G.load_state_dict(fixed); G.eval(); return G

def load_verifier():
    V = VerifierCNN(N_CLASSES).to(device)
    p = MODELS_DIR/"verifier_final.pt"
    if p.exists():
        V.load_state_dict(torch.load(p, map_location=device)); V.eval(); return V
    return None

def run(args):
    out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    cls_name = CLASS_NAMES[args.class_id].replace("/","_").replace(" ","_")

    print("\n" + "="*55)
    print("  GENERATION PARAMETERS")
    print("="*55)
    print(f"  Class ID    : {args.class_id} — {CLASS_NAMES[args.class_id]}")
    print(f"  Num samples : {args.num_samples}")
    print(f"  Noise scale : {args.noise_scale}")
    print(f"  Temperature : {args.temperature}")
    print(f"  Seed        : {args.seed}")
    print(f"  Threshold   : {args.confidence_threshold}")
    print(f"  Output dir  : {out_dir}")
    print("="*55 + "\n")

    G = load_generator(); V = load_verifier()
    if args.seed: torch.manual_seed(args.seed)

    oh = torch.zeros(1, N_CLASSES, device=device); oh[0, args.class_id] = 1.0
    all_samples = []; remaining = args.num_samples
    with tqdm(total=args.num_samples, desc="Generating") as pbar:
        while remaining > 0:
            bsz = min(500, remaining)
            z = torch.randn(bsz, LATENT_DIM, device=device) * args.noise_scale * args.temperature
            with torch.no_grad():
                s = G(z, oh.expand(bsz,-1)).cpu().numpy()
            all_samples.append(s); remaining -= bsz; pbar.update(bsz)
    X = np.concatenate(all_samples)

    # Verify
    if V:
        X_t = torch.tensor(X, dtype=torch.float32)
        all_conf, all_pred = [], []
        with torch.no_grad():
            for i in range(0, len(X_t), 256):
                xb = X_t[i:i+256].to(device)
                probs = F.softmax(V(xb), dim=1)
                conf, pred = probs.max(1)
                all_conf.append(conf.cpu().numpy()); all_pred.append(pred.cpu().numpy())
        confs = np.concatenate(all_conf); preds = np.concatenate(all_pred)
        accepted = (preds == args.class_id) & (confs >= args.confidence_threshold)
    else:
        confs = np.ones(len(X)); accepted = np.ones(len(X), dtype=bool)

    n_acc = accepted.sum()
    print(f"\n{'='*55}")
    print(f"  Requested : {args.num_samples}")
    print(f"  Accepted  : {n_acc} ({100*n_acc/args.num_samples:.1f}%)")
    print(f"  Mean conf : {confs[accepted].mean():.3f}")
    print(f"{'='*55}\n")

    X_out = X[accepted]; y_out = np.full(len(X_out), args.class_id, dtype=np.int64)
    np.save(out_dir/f"synthetic_ecg_{cls_name}_{ts}.npy", X_out)
    np.save(out_dir/f"synthetic_ecg_{cls_name}_{ts}_labels.npy", y_out)

    # Plot
    fig, axes = plt.subplots(1,3,figsize=(15,4),facecolor='#0d1117')
    ax = axes[0]; ax.set_facecolor('#1a1f2e')
    for sig in X_out[:50]: ax.plot(sig, alpha=0.3, color='#00C896', lw=0.7)
    ax.plot(X_out.mean(0), color='white', lw=2)
    ax.set_title(f"{CLASS_NAMES[args.class_id]} — {len(X_out)} samples", color='white')
    ax.tick_params(colors='white')
    ax2 = axes[1]; ax2.set_facecolor('#1a1f2e')
    ax2.hist(confs[accepted], bins=20, color='#00C896', alpha=0.8)
    ax2.axvline(args.confidence_threshold, color='red', lw=1.5, ls='--', label=f'threshold={args.confidence_threshold}')
    ax2.set_title("Confidence Distribution", color='white'); ax2.tick_params(colors='white'); ax2.legend(fontsize=8)
    ax3 = axes[2]; ax3.set_facecolor('#1a1f2e'); ax3.axis('off')
    ax3.text(0.05, 0.5,
        f"class_id: {args.class_id}\nclass: {CLASS_NAMES[args.class_id]}\n"
        f"samples: {args.num_samples}\nnoise_scale: {args.noise_scale}\n"
        f"temperature: {args.temperature}\nseed: {args.seed}\n"
        f"threshold: {args.confidence_threshold}\naccepted: {n_acc}/{args.num_samples}",
        va='center', transform=ax3.transAxes, fontsize=10, color='white', fontfamily='monospace')
    plt.tight_layout()
    plt.savefig(out_dir/f"synthetic_ecg_{cls_name}_{ts}_plot.png",
                dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    print(f"✓ Files saved to {out_dir}/")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--class_id",             type=int,   default=0)
    p.add_argument("--num_samples",          type=int,   default=100)
    p.add_argument("--noise_scale",          type=float, default=1.0)
    p.add_argument("--temperature",          type=float, default=1.0)
    p.add_argument("--seed",                 type=int,   default=42)
    p.add_argument("--confidence_threshold", type=float, default=0.80)
    p.add_argument("--output_dir",           type=str,   default="./outputs")
    run(p.parse_args())
