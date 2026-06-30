"""
step05_train.py
---------------
Phase 5 — Model training

Features:
  ✓ AdamW optimizer with weight decay
  ✓ OneCycleLR scheduler with warmup
  ✓ Early stopping
  ✓ Automatic best model saving
  ✓ Loss / accuracy logging per epoch
  ✓ Progress bar with tqdm

Run: python src/step05_train.py
"""

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from transformers import AutoTokenizer
import open_clip
from tqdm import tqdm
import numpy as np
import json
import warnings
warnings.filterwarnings("ignore")

from src.config import (
    TEXT_MODEL_NAME, CLIP_MODEL_NAME, CLIP_PRETRAINED,
    BATCH_SIZE, NUM_EPOCHS, LEARNING_RATE, WEIGHT_DECAY,
    WARMUP_RATIO, EARLY_STOP_PAT, RANDOM_SEED,
    SAVE_BEST, OUTPUT_DIR, PROC_DIR
)
from src.step03_dataset import build_dataloaders
from src.step04_model import MultimodalFakeNewsDetector


def set_seed(seed=RANDOM_SEED):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True


def compute_metrics(all_preds, all_labels):
    from sklearn.metrics import accuracy_score, f1_score
    acc = accuracy_score(all_labels, all_preds)
    f1  = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    return acc, f1


def train_one_epoch(model, loader, optimizer, scheduler, criterion, device, epoch):
    model.train()
    total_loss = 0.0
    all_preds, all_labels = [], []

    pbar = tqdm(loader, desc=f"  Train Epoch {epoch}", leave=False, ncols=90)
    for batch in pbar:
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        pixel_values   = batch["pixel_values"].to(device)
        labels         = batch["label"].to(device)

        optimizer.zero_grad()
        logits = model(input_ids, attention_mask, pixel_values)
        loss   = criterion(logits, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        preds = torch.argmax(logits, dim=-1).cpu().numpy()
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.cpu().numpy().tolist())
        pbar.set_postfix({"loss": f"{loss.item():.4f}", "lr": f"{scheduler.get_last_lr()[0]:.2e}"})

    avg_loss = total_loss / len(loader)
    acc, f1  = compute_metrics(all_preds, all_labels)
    return avg_loss, acc, f1


@torch.no_grad()
def evaluate(model, loader, criterion, device, split="Val"):
    model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []

    for batch in tqdm(loader, desc=f"  {split}", leave=False, ncols=90):
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        pixel_values   = batch["pixel_values"].to(device)
        labels         = batch["label"].to(device)

        logits = model(input_ids, attention_mask, pixel_values)
        loss   = criterion(logits, labels)
        total_loss += loss.item()
        preds = torch.argmax(logits, dim=-1).cpu().numpy()
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.cpu().numpy().tolist())

    avg_loss = total_loss / len(loader)
    acc, f1  = compute_metrics(all_preds, all_labels)
    return avg_loss, acc, f1


class EarlyStopping:
    def __init__(self, patience=EARLY_STOP_PAT, mode="min"):
        self.patience  = patience
        self.mode      = mode
        self.best      = float("inf") if mode == "min" else float("-inf")
        self.counter   = 0
        self.triggered = False

    def step(self, metric):
        improved = (self.mode == "min" and metric < self.best) or \
                   (self.mode == "max" and metric > self.best)
        if improved:
            self.best    = metric
            self.counter = 0
            return True
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.triggered = True
            return False


def train():
    set_seed()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"\n{'='*60}")
    print(f"   STEP 5 — MODEL TRAINING")
    print(f"{'='*60}")
    print(f"  Device     : {device.upper()}")
    print(f"  Epochs     : {NUM_EPOCHS}")
    print(f"  Batch size : {BATCH_SIZE}")
    print(f"  LR         : {LEARNING_RATE}")

    print(f"\n[1/4] Loading tokenizer and CLIP preprocess...")
    tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL_NAME)
    _, _, clip_preprocess = open_clip.create_model_and_transforms(
        CLIP_MODEL_NAME, pretrained=CLIP_PRETRAINED
    )

    print(f"\n[2/4] Building DataLoaders...")
    train_loader, val_loader, _ = build_dataloaders(
        tokenizer, clip_preprocess, batch_size=BATCH_SIZE
    )

    print(f"\n[3/4] Initializing model...")
    model = MultimodalFakeNewsDetector(freeze_text=False, freeze_image=True).to(device)
    total, trainable = model.count_parameters()
    print(f"  Trainable params: {trainable:,} / {total:,}")

    no_decay = ["bias", "LayerNorm.weight"]
    optimizer_params = [
        {"params": [p for n, p in model.named_parameters()
                    if not any(nd in n for nd in no_decay) and p.requires_grad],
         "weight_decay": WEIGHT_DECAY},
        {"params": [p for n, p in model.named_parameters()
                    if any(nd in n for nd in no_decay) and p.requires_grad],
         "weight_decay": 0.0},
    ]
    optimizer = AdamW(optimizer_params, lr=LEARNING_RATE)

    total_steps = len(train_loader) * NUM_EPOCHS
    scheduler   = OneCycleLR(optimizer, max_lr=LEARNING_RATE,
                              total_steps=total_steps, pct_start=WARMUP_RATIO)

    import pandas as pd
    train_df = pd.read_csv(PROC_DIR / "train.csv")
    n_real   = (train_df["label"] == 0).sum()
    n_fake   = (train_df["label"] == 1).sum()
    w_real   = len(train_df) / (2 * n_real)
    w_fake   = len(train_df) / (2 * n_fake)
    class_weights = torch.tensor([w_real, w_fake], dtype=torch.float).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    print(f"  Class weights: Real={w_real:.3f}, Fake={w_fake:.3f}")

    print(f"\n[4/4] Starting training...\n")
    early_stop = EarlyStopping(patience=EARLY_STOP_PAT, mode="min")
    history    = []

    header = (f"{'Epoch':>5} | {'Train Loss':>10} {'Train Acc':>9} {'Train F1':>8} | "
              f"{'Val Loss':>8} {'Val Acc':>7} {'Val F1':>6} | {'Status':>10}")
    print(header)
    print("-" * len(header))

    for epoch in range(1, NUM_EPOCHS + 1):
        tr_loss, tr_acc, tr_f1   = train_one_epoch(model, train_loader, optimizer, scheduler, criterion, device, epoch)
        val_loss, val_acc, val_f1 = evaluate(model, val_loader, criterion, device, "Val")

        improved = early_stop.step(val_loss)
        status   = "✓ BEST" if improved else f"({early_stop.counter}/{EARLY_STOP_PAT})"

        print(f"{epoch:>5} | {tr_loss:>10.4f} {tr_acc:>9.4f} {tr_f1:>8.4f} | "
              f"{val_loss:>8.4f} {val_acc:>7.4f} {val_f1:>6.4f} | {status}")

        history.append({"epoch": epoch,
                        "train_loss": tr_loss, "train_acc": tr_acc, "train_f1": tr_f1,
                        "val_loss": val_loss, "val_acc": val_acc, "val_f1": val_f1})

        if improved:
            torch.save({"epoch": epoch, "model_state": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "val_loss": val_loss, "val_acc": val_acc, "val_f1": val_f1}, SAVE_BEST)

        if early_stop.triggered:
            print(f"\n  ⚠️  Early stopping at epoch {epoch} "
                  f"(no improvement for {EARLY_STOP_PAT} consecutive epochs)")
            break

    hist_path = OUTPUT_DIR / "training_history.json"
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)

    print(f"\n{'='*60}")
    print(f"✅ Training complete!")
    print(f"   Best val_loss : {early_stop.best:.4f}")
    print(f"   Model saved at: {SAVE_BEST}")
    print(f"   History saved : {hist_path}")
    print(f"\n   Next step: python src/step06_evaluate.py")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    train()
