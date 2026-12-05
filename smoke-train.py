#!/usr/bin/env python
"""Tiny synthetic CV training job for the offload-harness smoke test.

Trains a small CNN to classify the position of a bright blob in a synthetic
64x64 grayscale image (class 0 = blob top-left, class 1 = blob bottom-right).
No downloads, deterministic, runs in ~1-2 minutes on an RTX 5080.

Usage: python smoke-train.py <report-path.json>
Exit code 0 = training completed, report written.
"""
import json
import sys
import time
from pathlib import Path

import torch
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset

NUM_CLASSES = 2
IMG = 64
N_TRAIN = 1024
BATCH = 64
EPOCHS = 20


def make_dataset(device):
    g = torch.Generator().manual_seed(0)  # fully deterministic data
    X = torch.rand(N_TRAIN, 1, IMG, IMG, generator=g) * 0.15
    y = torch.randint(0, NUM_CLASSES, (N_TRAIN,), generator=g)
    yy, xx = torch.meshgrid(torch.arange(IMG), torch.arange(IMG), indexing="ij")
    for i in range(N_TRAIN):
        cx = IMG // 4 if y[i] == 0 else 3 * IMG // 4
        cy = IMG // 4 if y[i] == 0 else 3 * IMG // 4
        blob = torch.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / 30.0)
        X[i, 0] += blob * 0.85
    return X.to(device), y.to(device)


class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 16, 3, padding=1),
            nn.ReLU(),
        )
        self.head = nn.Linear(16 * IMG * IMG, NUM_CLASSES)

    def forward(self, x):
        return self.head(self.body(x).flatten(1))


def main():
    report_path = Path(sys.argv[1] if len(sys.argv) > 1 else "report.json")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)

    params = sum(p.numel() for p in TinyCNN().parameters())

    X, y = make_dataset(device)
    loader = DataLoader(TensorDataset(X, y), batch_size=BATCH, shuffle=True)

    model = TinyCNN().to(device)
    opt = optim.Adam(model.parameters(), lr=0.02)
    criterion = nn.CrossEntropyLoss()

    start = time.time()
    first_loss = None
    final_loss = None
    for epoch in range(EPOCHS):
        model.train()
        tot, correct = 0.0, 0
        for xb, yb in loader:
            opt.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            opt.step()
            tot += loss.item() * xb.size(0)
            with torch.no_grad():
                correct += (model(xb).argmax(1) == yb).sum().item()
        avg = tot / N_TRAIN
        accuracy = correct / N_TRAIN
        final_loss = avg
        if first_loss is None:
            first_loss = avg
        print(f"epoch {epoch+1}/{EPOCHS}  loss={avg:.4f}  acc={accuracy:.3f}", flush=True)

    elapsed = time.time() - start

    model.eval()
    with torch.no_grad():
        pred = model(X).argmax(1)
        final_accuracy = (pred == y).float().mean().item()

    peak_vram = (
        torch.cuda.max_memory_allocated(device) if device == "cuda" else 0
    )

    report = {
        "task": "synthetic-blob-classifier (smoke test)",
        "device": device,
        "model_params": params,
        "dataset_size": N_TRAIN,
        "epochs": EPOCHS,
        "first_epoch_loss": first_loss,
        "final_epoch_loss": final_loss,
        "final_accuracy": final_accuracy,
        "elapsed_seconds": round(elapsed, 2),
        "peak_vram_mib": round(peak_vram / (1024 * 1024), 1),
        "checkpoint": str(Path(__file__).parent / "smoke_cnn.pt"),
        "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    torch.save({"model_state_dict": model.state_dict(), "report": report}, report["checkpoint"])
    report["checkpoint_saved"] = True

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
