"""Step 3: Train Conditional WGAN-GP."""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
from tqdm import tqdm

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

BASE_DIR      = Path(__file__).parent
PROCESSED_DIR = BASE_DIR / "processed"
MODELS_DIR    = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

import sys; sys.path.insert(0, str(BASE_DIR))
from models_def import Generator, Discriminator, LATENT_DIM, N_CLASSES, SEGMENT_LEN

BATCH_SIZE       = 64
EPOCHS           = 200
LR_G, LR_D      = 0.0001, 0.0004
BETA1, BETA2     = 0.5, 0.9
N_CRITIC         = 5
GP_LAMBDA        = 10
CHECKPOINT_EVERY = 50

def one_hot(labels, n=N_CLASSES):
    oh = torch.zeros(len(labels), n, device=device)
    oh.scatter_(1, labels.view(-1,1).long(), 1)
    return oh

def sample_noise(bsz):
    return torch.randn(bsz, LATENT_DIM, device=device)

def sample_labels(bsz):
    return torch.randint(0, N_CLASSES, (bsz,), device=device)

def gradient_penalty(D, real, fake, label_oh):
    bsz   = real.size(0)
    alpha = torch.rand(bsz, 1, device=device).expand_as(real)
    interp = (alpha*real + (1-alpha)*fake).requires_grad_(True)
    d_interp = D(interp, label_oh)
    grads = torch.autograd.grad(d_interp, interp,
                grad_outputs=torch.ones_like(d_interp),
                create_graph=True, retain_graph=True)[0]
    return ((grads.norm(2, dim=1)-1)**2).mean()

def train():
    print("Loading training data ...")
    X_train = np.load(PROCESSED_DIR/"X_train.npy")
    y_train = np.load(PROCESSED_DIR/"y_train.npy")
    print(f"  {X_train.shape}")
    ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32),
                       torch.tensor(y_train, dtype=torch.long))
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True,
                        drop_last=True, num_workers=0,
                        pin_memory=(device.type=='cuda'))
    G = Generator().to(device)
    D = Discriminator().to(device)
    opt_G = optim.Adam(G.parameters(), lr=LR_G, betas=(BETA1,BETA2))
    opt_D = optim.Adam(D.parameters(), lr=LR_D, betas=(BETA1,BETA2))
    start_epoch = 1
    for ep in [150,100,50]:
        ckpt = MODELS_DIR/f"gan_epoch_{ep}.pt"
        if ckpt.exists():
            c = torch.load(ckpt, map_location=device)
            G.load_state_dict(c['G_state']); D.load_state_dict(c['D_state'])
            opt_G.load_state_dict(c['opt_G_state']); opt_D.load_state_dict(c['opt_D_state'])
            start_epoch = c['epoch']+1
            print(f"Resumed from epoch {c['epoch']}"); break
    print(f"Training epochs {start_epoch}–{EPOCHS}")
    for epoch in range(start_epoch, EPOCHS+1):
        G.train(); D.train()
        g_sum = d_sum = 0.0
        for real_x, real_y in loader:
            real_x, real_y = real_x.to(device), real_y.to(device)
            bsz = real_x.size(0); real_oh = one_hot(real_y)
            for _ in range(N_CRITIC):
                D.zero_grad()
                z = sample_noise(bsz); fy = sample_labels(bsz); foh = one_hot(fy)
                fake_x = G(z, foh).detach()
                gp = gradient_penalty(D, real_x, fake_x, real_oh)
                d_loss = D(fake_x,foh).mean()-D(real_x,real_oh).mean()+GP_LAMBDA*gp
                d_loss.backward(); opt_D.step()
            G.zero_grad()
            z = sample_noise(bsz); fy = sample_labels(bsz); foh = one_hot(fy)
            fake_x = G(z, foh)
            g_loss = -D(fake_x, foh).mean()
            g_loss.backward(); opt_G.step()
            g_sum += g_loss.item(); d_sum += d_loss.item()
        nb = len(loader)
        if epoch%10==0 or epoch==1:
            print(f"Epoch {epoch:>3}/{EPOCHS}  G={g_sum/nb:.4f}  D={d_sum/nb:.4f}")
        if epoch%CHECKPOINT_EVERY==0:
            torch.save({'epoch':epoch,'G_state':G.state_dict(),'D_state':D.state_dict(),
                        'opt_G_state':opt_G.state_dict(),'opt_D_state':opt_D.state_dict()},
                       MODELS_DIR/f"gan_epoch_{epoch}.pt")
            print(f"  ✓ Checkpoint: gan_epoch_{epoch}.pt")
    torch.save(G.state_dict(), MODELS_DIR/"generator_final.pt")
    torch.save(D.state_dict(), MODELS_DIR/"discriminator_final.pt")
    print(f"\n✓ Training complete.")

if __name__ == "__main__":
    print("="*60); print("STEP 3 — Train Conditional WGAN-GP"); print("="*60)
    train()
