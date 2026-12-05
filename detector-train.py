#!/usr/bin/env python
"""Small AI image detector job for the offload-harness.

Trains a tiny CNN on the lab-verified natural-vs-treated jadeite certificate
dataset (dataset_cert_v14) from scratch.

Protocol:
  - folds 0-3 -> train
  - fold  4   -> held-out validation
  - binary classification: 0 = natural, 1 = treated
  - small CNN, fp32, ~0.4M params, 128x128 RGB inputs
  - reports accuracy / AUC / treated-caught at 90% naturals natural

Usage: python detector-train.py <report-path.json> [--epochs N] [--batch N] [--lr F] [--out PATH]
Exit code 0 = completed; report written.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset
from PIL import Image

# Root of the certificate dataset (manifest.json + per-fold image folders).
# Override with the VRAM_SWAP_DATASET_ROOT environment variable, or edit here.
ROOT = Path(os.environ.get("VRAM_SWAP_DATASET_ROOT", r"C:\path\to\dataset_cert_v14"))
SCRIPT_DIR = Path(__file__).resolve().parent
IMG_SIZE = 128
DEFAULT_REPORT = SCRIPT_DIR / "detector-report.json"
DEFAULT_OUT = SCRIPT_DIR / "detector_cnn.pt"
BATCH = 128
EPOCHS = 12
LR = 3e-4
NUM_CLASSES = 2
SEED = 0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class CertDataset(Dataset):
    def __init__(self, rows, transform):
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        img = Image.open(ROOT / r["file"]).convert("RGB")
        x = self.transform(img)
        y = torch.tensor(r["label"], dtype=torch.long)
        return x, y


class SmallCNN(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def auc_of(y_true, y_prob):
    from sklearn.metrics import roc_auc_score
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    if len(set(y_true)) != 2:
        return None
    return float(roc_auc_score(y_true, y_prob))


def metrics_at(y_true, y_prob, threshold=0.5):
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    pred = (y_prob >= threshold).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    nat = tn + fp
    tr = tp + fn
    return {
        "auc": auc_of(y_true, y_prob),
        "accuracy": float((tp + tn) / max(1, len(y_true))),
        "precision_treated": float(tp / max(1, tp + fp)),
        "recall_treated": float(tp / max(1, tp + fn)),
        "natural_kept": float(tn / max(1, nat)),
        "treated_caught": float(tp / max(1, tr)),
        "n_treated": tr,
        "n_treated_caught": tp,
        "n_natural": nat,
        "n_natural_kept": tn,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("report_path", nargs="?", default=str(DEFAULT_REPORT))
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()

    report_path = Path(args.report_path)
    out_path = Path(args.out)
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    manifest = json.load(open(ROOT / "manifest.json", encoding="utf-8"))
    rows = [r for r in manifest if (ROOT / r["file"]).exists()]
    train_rows = [r for r in rows if r["fold"] != 4]
    val_rows = [r for r in rows if r["fold"] == 4]
    n_treated_train = sum(1 for r in train_rows if r["label"] == 1)
    n_treated_val = sum(1 for r in val_rows if r["label"] == 1)
    n_natural_train = len(train_rows) - n_treated_train
    print(f"dataset rows={len(rows)}  train={len(train_rows)} (natural {n_natural_train}, treated {n_treated_train})  val={len(val_rows)} (natural {len(val_rows) - n_treated_val}, treated {n_treated_val})", flush=True)

    from torchvision import transforms as T
    tfm_train = T.Compose([
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.RandomHorizontalFlip(0.5),
        T.ColorJitter(0.15, 0.15, 0.15, 0.03),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])
    tfm_val = T.Compose([
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])

    train_ds = CertDataset(train_rows, tfm_train)
    val_ds = CertDataset(val_rows, tfm_val)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=2, pin_memory=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=2, pin_memory=True)

    model = SmallCNN().to(DEVICE)
    params = sum(p.numel() for p in model.parameters())
    print(f"model params={params:,}", flush=True)

    opt = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(
        [1.0, float(n_natural_train / max(1, n_treated_train))], device=DEVICE
    ))

    start = time.time()
    best_auc = -1.0
    best_state = None
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        tot, correct = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            opt.step()
            tot += loss.item() * xb.size(0)
            correct += (out.argmax(1) == yb).sum().item()
        train_loss = tot / len(train_rows)
        train_acc = correct / len(train_rows)

        model.eval()
        val_probs, val_labels = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(DEVICE)
                probs = torch.softmax(model(xb), dim=1)[:, 1]
                val_probs.append(probs.cpu())
                val_labels.append(yb.cpu())
        val_probs = torch.cat(val_probs)
        val_labels = torch.cat(val_labels)
        met = metrics_at(val_labels.numpy(), val_probs.numpy())
        print(f"epoch {epoch}/{args.epochs}  train_loss={train_loss:.4f}  train_acc={train_acc:.3f}  val_auc={met['auc']:.4f}  val_acc={met['accuracy']:.3f}  treated_caught={met['treated_caught']:.3f}", flush=True)
        history.append({
            "epoch": epoch,
            "train_loss": float(train_loss),
            "train_acc": float(train_acc),
            "val_auc": met["auc"],
            "val_acc": met["accuracy"],
            "treated_caught": met["treated_caught"],
            "natural_kept": met["natural_kept"],
        })
        if met["auc"] is not None and met["auc"] > best_auc:
            best_auc = met["auc"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    elapsed = time.time() - start

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_probs, val_labels = [], []
        for xb, yb in val_loader:
            xb = xb.to(DEVICE)
            probs = torch.softmax(model(xb), dim=1)[:, 1]
            val_probs.append(probs.cpu())
            val_labels.append(yb.cpu())
        val_probs = torch.cat(val_probs).numpy()
        val_labels = torch.cat(val_labels).numpy()

    final = metrics_at(val_labels, val_probs)

    # operating point: threshold that keeps >=90% of naturals natural
    nat_scores = val_probs[val_labels == 0]
    tr_mask = val_labels == 1
    sorted_nat = np.sort(nat_scores)
    if len(sorted_nat) > 0:
        idx = int(0.90 * len(sorted_nat))
        threshold = float(sorted_nat[max(0, idx - 1)])
    else:
        threshold = 0.5
    tp = int(((val_probs >= threshold) & tr_mask).sum())
    treated_caught_at90 = float(tp / max(1, int(tr_mask.sum()))) if tr_mask.sum() else None

    peak_vram = torch.cuda.max_memory_allocated(DEVICE) if DEVICE == "cuda" else 0

    report = {
        "task": "treated-vs-natural jadeite certificate classifier (small CNN, from scratch)",
        "device": DEVICE,
        "model_params": params,
        "dataset": str(ROOT),
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "train_treated": n_treated_train,
        "val_treated": n_treated_val,
        "epochs": args.epochs,
        "best_epoch_auc": best_auc,
        "final_val_auc": float(final["auc"]) if final["auc"] is not None else None,
        "final_val_accuracy": float(final["accuracy"]),
        "treated_caught_at_90pct_naturals": treated_caught_at90,
        "threshold_90pct_naturals": threshold,
        "elapsed_seconds": round(elapsed, 1),
        "peak_vram_mib": round(peak_vram / (1024 * 1024), 1),
        "checkpoint": str(out_path),
        "history": history,
        "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "report": report, "img_size": IMG_SIZE, "num_classes": NUM_CLASSES}, out_path)

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "history"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
