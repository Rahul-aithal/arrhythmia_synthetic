"""Step 5: Train 1D-CNN verifier on REAL data only."""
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
from models_def import VerifierCNN, N_CLASSES

BATCH_SIZE = 128
EPOCHS     = 30
LR         = 0.001

def train():
    print("Loading real data ...")
    X_train = np.load(PROCESSED_DIR/"X_train.npy")
    y_train = np.load(PROCESSED_DIR/"y_train.npy")
    X_test  = np.load(PROCESSED_DIR/"X_test.npy")
    y_test  = np.load(PROCESSED_DIR/"y_test.npy")
    print(f"  Train: {X_train.shape}  Test: {X_test.shape}")

    train_ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32),
                             torch.tensor(y_train, dtype=torch.long))
    test_ds  = TensorDataset(torch.tensor(X_test,  dtype=torch.float32),
                             torch.tensor(y_test,  dtype=torch.long))
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = VerifierCNN(N_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    for epoch in range(1, EPOCHS+1):
        model.train(); total_loss = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward(); optimizer.step()
            total_loss += loss.item()
        if epoch % 5 == 0 or epoch == 1:
            model.eval(); correct = total = 0
            with torch.no_grad():
                for xb, yb in test_loader:
                    xb, yb = xb.to(device), yb.to(device)
                    preds = model(xb).argmax(1)
                    correct += (preds==yb).sum().item(); total += len(yb)
            acc = correct/total
            print(f"Epoch {epoch:>3}/{EPOCHS}  Loss={total_loss/len(train_loader):.4f}  Acc={acc:.4f}")

    # Final accuracy
    model.eval(); correct = total = 0
    with torch.no_grad():
        for xb, yb in test_loader:
            xb, yb = xb.to(device), yb.to(device)
            preds = model(xb).argmax(1)
            correct += (preds==yb).sum().item(); total += len(yb)
    final_acc = correct/total
    print(f"\n✓ Final verifier accuracy: {final_acc:.4f} ({100*final_acc:.1f}%)")

    torch.save(model.state_dict(), MODELS_DIR/"verifier_final.pt")
    np.save(MODELS_DIR/"verifier_accuracy.npy", np.array([final_acc]))
    print(f"✓ Saved verifier_final.pt + verifier_accuracy.npy")

if __name__ == "__main__":
    print("="*60); print("STEP 5 — Train Verifier CNN"); print("="*60)
    train()
