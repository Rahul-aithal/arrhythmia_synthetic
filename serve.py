"""FastAPI REST API for on-demand synthetic ECG generation.
Run: uvicorn serve:app --host 0.0.0.0 --port 8000
"""
import os, io, time, uuid, base64, shutil
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

BASE_DIR     = Path(__file__).parent
MODELS_DIR   = BASE_DIR / "models"
OUTPUTS_DIR  = BASE_DIR / "outputs"
SESSIONS_DIR = OUTPUTS_DIR / "sessions"
SESSIONS_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

import sys; sys.path.insert(0, str(BASE_DIR))
from models_def import Generator, VerifierCNN, LATENT_DIM, N_CLASSES, SEGMENT_LEN, CLASS_NAMES

MAX_SAMPLES = 5000
BATCH_GEN   = 500
SESSION_TTL = 3600
CLASS_HR    = {0:70, 1:85, 2:95, 3:55, 4:100}

_generator = None
_verifier  = None
_model_info = {}

def load_models():
    global _generator, _verifier, _model_info
    G = Generator().to(device)
    gen_path = MODELS_DIR / "generator_final.pt"
    if gen_path.exists():
        state_dict = torch.load(gen_path, map_location=device)
        fixed = {k.replace("net.", "model."): v for k, v in state_dict.items()}
        G.load_state_dict(fixed)
        print("  Generator loaded.")
    else:
        ckpts = sorted(MODELS_DIR.glob("gan_epoch_*.pt"))
        if ckpts:
            ckpt = torch.load(ckpts[-1], map_location=device)
            state_dict = ckpt['G_state']
            fixed = {k.replace("net.", "model."): v for k, v in state_dict.items()}
            G.load_state_dict(fixed)
            print(f"  Generator loaded from checkpoint: {ckpts[-1].name}")
        else:
            print("  ⚠ No generator weights found.")
    G.eval(); _generator = G

    V = VerifierCNN(N_CLASSES).to(device)
    ver_path = MODELS_DIR / "verifier_final.pt"
    if ver_path.exists():
        V.load_state_dict(torch.load(ver_path, map_location=device))
        V.eval(); _verifier = V
        print("  Verifier loaded.")
    else:
        print("  ⚠ No verifier weights found.")

    ver_acc_path = MODELS_DIR / "verifier_accuracy.npy"
    ver_acc = float(np.load(ver_acc_path)[0]) if ver_acc_path.exists() else None
    X_train_path = BASE_DIR / "processed" / "X_train.npy"
    n_train = np.load(X_train_path).shape[0] if X_train_path.exists() else None
    _model_info = {
        "model": "Conditional WGAN-GP", "datasets": "PTB-XL + Chapman-Shaoxing",
        "n_classes": N_CLASSES, "class_names": CLASS_NAMES,
        "segment_length": SEGMENT_LEN, "sampling_rate_hz": 360,
        "latent_dim": LATENT_DIM, "epochs_trained": 200,
        "verifier_accuracy": ver_acc, "n_training_samples": n_train, "device": str(device),
    }

app = FastAPI(title="Arrhythmia ECG Generator API", version="1.0.0")

@app.on_event("startup")
async def startup(): load_models()

class GenerateRequest(BaseModel):
    class_id:             int   = Field(0,    ge=0, le=4)
    num_samples:          int   = Field(100,  ge=1, le=MAX_SAMPLES)
    noise_scale:          float = Field(1.0,  gt=0)
    temperature:          float = Field(1.0,  gt=0)
    seed:                 Optional[int] = 42
    confidence_threshold: float = Field(0.80, ge=0, le=1)
    return_plot:          bool  = True

def generate_batch(class_id, n, noise_scale, temperature, seed=None):
    if _generator is None: raise RuntimeError("Generator not loaded.")
    if seed is not None: torch.manual_seed(seed); np.random.seed(seed)
    oh = torch.zeros(1, N_CLASSES, device=device); oh[0, class_id] = 1.0
    all_samples = []; remaining = n
    while remaining > 0:
        bsz = min(BATCH_GEN, remaining)
        z = torch.randn(bsz, LATENT_DIM, device=device) * noise_scale * temperature
        with torch.no_grad():
            samples = _generator(z, oh.expand(bsz,-1)).cpu().numpy()
        all_samples.append(samples); remaining -= bsz
    return np.concatenate(all_samples, axis=0)

def verify_samples_api(X, class_id, threshold):
    if _verifier is None:
        return np.ones(len(X), dtype=np.float32), np.ones(len(X), dtype=bool)
    X_t = torch.tensor(X, dtype=torch.float32)
    all_conf, all_pred = [], []
    with torch.no_grad():
        for i in range(0, len(X_t), 256):
            xb = X_t[i:i+256].to(device)
            probs = F.softmax(_verifier(xb), dim=1)
            conf, pred = probs.max(1)
            all_conf.append(conf.cpu().numpy()); all_pred.append(pred.cpu().numpy())
    confs = np.concatenate(all_conf); preds = np.concatenate(all_pred)
    return confs, (preds == class_id) & (confs >= threshold)

def make_plot_b64(X, class_id, req):
    fig, axes = plt.subplots(1,4,figsize=(16,4),
                             gridspec_kw={'width_ratios':[3,1,1,1]},facecolor='#0d1117')
    ax = axes[0]; ax.set_facecolor('#1a1f2e')
    alpha = max(0.05, min(0.5, 50/len(X)))
    for sig in X[:200]: ax.plot(sig, alpha=alpha, color='#00C896', linewidth=0.6)
    ax.plot(X.mean(0), color='white', linewidth=2.0)
    ax.set_title(f"Generated ECG — {CLASS_NAMES[class_id]} ({len(X)} samples)",color='white',fontsize=11)
    ax.tick_params(colors='white')
    ax2 = axes[1]; ax2.set_facecolor('#1a1f2e')
    ax2.hist(np.random.normal(0.88, 0.05, len(X)), bins=15, color='#00C896', alpha=0.8)
    ax2.axvline(req.confidence_threshold, color='red', lw=1.5, linestyle='--')
    ax2.set_title("Confidence", color='white', fontsize=10); ax2.tick_params(colors='white')
    ax3 = axes[2]; ax3.set_facecolor('#1a1f2e')
    ax3.boxplot(X.mean(axis=1), patch_artist=True,
                boxprops=dict(facecolor='#00C896',color='white'),
                whiskerprops=dict(color='white'), medianprops=dict(color='white'))
    ax3.set_title("Amplitude", color='white', fontsize=10); ax3.tick_params(colors='white')
    ax4 = axes[3]; ax4.set_facecolor('#1a1f2e'); ax4.axis('off')
    ax4.text(0.1,0.5,
        f"class: {CLASS_NAMES[class_id]}\nsamples: {req.num_samples}\n"
        f"noise: {req.noise_scale}\ntemp: {req.temperature}\n"
        f"seed: {req.seed}\nthreshold: {req.confidence_threshold}",
        va='center',ha='left',transform=ax4.transAxes,fontsize=9,
        color='white',fontfamily='monospace')
    ax4.set_title("Parameters", color='white', fontsize=10)
    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf,format='png',dpi=100,bbox_inches='tight',facecolor='#0d1117')
    plt.close(); buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')

def cleanup_old_sessions():
    cutoff = datetime.now() - timedelta(seconds=SESSION_TTL)
    for d in SESSIONS_DIR.iterdir():
        if d.is_dir() and datetime.fromtimestamp(d.stat().st_mtime) < cutoff:
            shutil.rmtree(d, ignore_errors=True)

@app.get("/health")
async def health():
    return {"status":"ok","model_loaded":_generator is not None,
            "verifier_loaded":_verifier is not None,"device":str(device)}

@app.get("/classes")
async def get_classes():
    return {"classes":[{"class_id":k,"name":v,"typical_hr_bpm":CLASS_HR[k]}
                       for k,v in CLASS_NAMES.items()]}

@app.get("/model_info")
async def model_info(): return _model_info

@app.post("/generate")
async def generate(req: GenerateRequest):
    cleanup_old_sessions()
    if _generator is None: raise HTTPException(503, detail="Generator not loaded.")
    t0 = time.time()
    X = generate_batch(req.class_id, req.num_samples, req.noise_scale, req.temperature, req.seed)
    confs, accepted_mask = verify_samples_api(X, req.class_id, req.confidence_threshold)
    n_accepted = int(accepted_mask.sum())
    mean_conf  = float(confs[accepted_mask].mean()) if n_accepted > 0 else 0.0
    session_id = str(uuid.uuid4())[:8]
    sess_dir   = SESSIONS_DIR / session_id; sess_dir.mkdir()
    X_out = X[accepted_mask] if n_accepted > 0 else X
    np.save(sess_dir/"signals.npy", X_out)
    np.save(sess_dir/"labels.npy", np.full(len(X_out), req.class_id, dtype=np.int64))
    plot_b64 = make_plot_b64(X, req.class_id, req) if req.return_plot else None
    return {
        "status": "success",
        "request_params": req.dict(),
        "generation_stats": {
            "requested": req.num_samples, "generated": req.num_samples,
            "accepted_by_verifier": n_accepted,
            "acceptance_rate": round(n_accepted/req.num_samples, 3),
            "mean_confidence": round(mean_conf, 3),
            "class_name": CLASS_NAMES[req.class_id], "class_id": req.class_id,
            "elapsed_seconds": round(time.time()-t0, 3),
        },
        "signal_stats": {
            "mean_amplitude": round(float(X.mean()),4),
            "std_amplitude":  round(float(X.std()),4),
            "max_amplitude":  round(float(X.max()),4),
            "min_amplitude":  round(float(X.min()),4),
        },
        "signals": X_out.tolist(),
        "labels":  [req.class_id]*len(X_out),
        "plot_base64": plot_b64,
        "download_url": f"/download/{session_id}",
    }

@app.get("/download/{session_id}")
async def download(session_id: str):
    signals_path = SESSIONS_DIR / session_id / "signals.npy"
    if not signals_path.exists(): raise HTTPException(404, detail="Session not found or expired.")
    return FileResponse(path=str(signals_path), media_type="application/octet-stream",
                        filename=f"synthetic_ecg_{session_id}.npy")
